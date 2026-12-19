#!/usr/bin/env python3
"""
Maritime MCP Server for Jetson Orin Nano
=========================================
Provides tool-calling capabilities for autonomous maritime research.
Uses FastMCP to expose functions that an LLM can call.
"""

import sys

# When run as an MCP server over stdio, stdout is reserved for MCP's JSON messages.
# Any print() there (ours, vision.py, yolo_detection.py, the U-Net code) corrupts
# the stream, so send print() output to stderr instead. MCP writes through
# sys.stdout.buffer, which stays the real stdout.
class _PrintsToStderr:
    def __init__(self, real_stdout):
        self.buffer = real_stdout.buffer

    def write(self, text):
        return sys.stderr.write(text)

    def flush(self):
        sys.stderr.flush()


if __name__ == "__main__":
    sys.stdout = _PrintsToStderr(sys.stdout)


import asyncio
import random
import math
from datetime import datetime
from typing import Optional
from mcp.server.fastmcp import FastMCP
from helm_guard import guard_heading, guard_speed, signed_turn
from rfdetr_detection import detect_vessels_rfdetr as _detect_vessels_rfdetr
from llm_maritime_detection import detect_llm_maritime as _detect_llm_maritime

# Import vision module for segmentation
from freshness import report_freshness
from vision import (
    capture_environment as _capture_environment,
    segment_navigable_water as _segment_navigable_water,
    get_current_capture_status,
    get_available_images,
    get_unused_images,
    get_capture_log_summary,
    reset_capture_log as _reset_capture_log,
    preload_model as preload_segmentation_model,
    detect_edges,
    analyze_for_obstacles,
    save_segmentation_visualization,
    CAMERA_FOV_DEGREES,
    IMAGE_OUTPUT_DIR
)

# Import YOLO module for vessel detection
from colregs_fusion import fuse as fuse_colregs
from yolo_detection import (
    detect_vessels as _detect_vessels,
    detect_vessels_from_capture as _detect_vessels_from_capture,
    preload_yolo_model,
    get_colregs_action,
    VESSEL_CLASSES,
    COLREGS_PRIORITY
)

# Initialize the MCP server
mcp = FastMCP("Maritime Navigation Server")

# ===============================================================================
# Simulated State (replace with real sensor data later)
# ===============================================================================
vessel_state = {
    "latitude": 37.8044,
    "longitude": -122.2712,
    "heading": 45.0,
    "speed": 5.0,
    "timestamp": datetime.now().isoformat()
}

# Simulated waypoints (would come from NetworkX graph)
waypoints = [
    {"id": "WP1", "lat": 37.8100, "lon": -122.2700, "name": "Channel Marker A"},
    {"id": "WP2", "lat": 37.8200, "lon": -122.2650, "name": "Harbor Entrance"},
    {"id": "WP3", "lat": 37.8300, "lon": -122.2600, "name": "Berth 7"},
]


# ===============================================================================
# Navigation Tools
# ===============================================================================

@mcp.tool()
def get_vessel_position() -> dict:
    """
    Get the current position and state of our vessel.
    Returns latitude, longitude, heading (degrees), and speed (knots).
    """
    vessel_state["timestamp"] = datetime.now().isoformat()
    return vessel_state


@mcp.tool()
def set_heading(new_heading: float) -> dict:
    """
    Set a new heading for the vessel.
    
    Args:
        new_heading: The desired heading in degrees (0-360, where 0 is North)
    
    Returns:
        Confirmation with old and new heading
    """
    old_heading = vessel_state["heading"]
    guard = guard_heading(old_heading, new_heading)
    if not guard["ok"]:
        return {"status": "rejected", "old_heading": old_heading,
                "new_heading": old_heading, "reason": guard["reason"]}
    vessel_state["heading"] = guard["heading"]
    turn = signed_turn(old_heading, vessel_state["heading"])
    return {
        "status": "limited" if guard["limited"] else "success",
        "old_heading": old_heading,
        "new_heading": vessel_state["heading"],
        "requested_heading": guard["requested"],
        "turn_direction": "none" if turn == 0 else ("starboard" if turn > 0 else "port"),
        "reason": guard["reason"]
    }


@mcp.tool()
def set_speed(new_speed: float) -> dict:
    """
    Set a new speed for the vessel.
    
    Args:
        new_speed: The desired speed in knots (0-15 range for safety)
    
    Returns:
        Confirmation with old and new speed
    """
    old_speed = vessel_state["speed"]
    guard = guard_speed(old_speed, new_speed)
    if not guard["ok"]:
        return {"status": "rejected", "old_speed": old_speed,
                "new_speed": old_speed, "reason": guard["reason"]}
    vessel_state["speed"] = guard["speed"]
    return {
        "status": "limited" if guard["limited"] else "success",
        "old_speed": old_speed,
        "new_speed": vessel_state["speed"],
        "requested_speed": guard["requested"],
        "reason": guard["reason"]
    }


# ===============================================================================
# Perception Tools - Vision (Real Segmentation Model)
# ===============================================================================

@mcp.tool()
def capture_environment(source: str = "auto", auto_analyze: bool = True) -> dict:
    """
    Capture an image of the environment for analysis.
    
    In simulation mode, selects an image from the input directory.
    In production, this would trigger the camera.
    
    When auto_analyze=True (default), automatically runs the full perception pipeline:
    1. Captures/selects image
    2. Runs water segmentation
    3. Detects edges and obstacles
    4. If should_invoke_yolo=True, runs YOLO vessel detection
    5. If vessels detected, analyzes COLREGS situation
    
    Args:
        source: "auto" to select next image, or filename for specific image
        auto_analyze: If True, automatically run full perception pipeline after capture
    
    Returns:
        If auto_analyze=False: Simple capture status
        If auto_analyze=True: Complete analysis including segmentation, YOLO (if triggered), and COLREGS
    """
    # Stage 1: Capture image
    capture_result = _capture_environment(source)
    
    if not auto_analyze or capture_result.get("status") != "captured":
        return capture_result
    
    # Auto-analyze mode: run full perception pipeline
    results = {
        "timestamp": datetime.now().isoformat(),
        "pipeline_mode": "autonomous",
        "stages": {
            "1_capture": {
                "status": "success",
                "filename": capture_result.get("filename"),
                "remaining_unused": capture_result.get("remaining_unused")
            }
        }
    }
    
    # Stage 2: Water Segmentation
    seg_result = _segment_navigable_water()
    if seg_result.get("status") == "success":
        obstacle_analysis = seg_result.get("obstacle_analysis", {})
        results["stages"]["2_segmentation"] = {
            "status": "success",
            "navigability": seg_result.get("navigability"),
            "min_distance_ft": seg_result.get("summary", {}).get("min_distance_ft"),
            "avg_distance_ft": seg_result.get("summary", {}).get("avg_distance_ft"),
            "closest_obstacles": seg_result.get("closest_obstacles", [])[:3],
            "should_invoke_yolo": obstacle_analysis.get("should_invoke_yolo", False),
            "urgency": obstacle_analysis.get("urgency", "NONE")
        }
        
        # Stage 3: YOLO Detection (conditional)
        should_run_yolo = obstacle_analysis.get("should_invoke_yolo", False)
        results["stages"]["3_yolo"] = {"triggered": should_run_yolo}
        
        if should_run_yolo:
            yolo_result = _detect_vessels_from_capture()
            if yolo_result.get("status") == "success":
                detections = yolo_result.get("detections", [])
                colregs = yolo_result.get("colregs_summary", {})
                
                results["stages"]["3_yolo"].update({
                    "status": "success",
                    "detection_count": len(detections),
                    "detections": detections,
                    "colregs_action_required": colregs.get("action_required", False),
                    "colregs_message": colregs.get("message", "")
                })
                
                # Stage 4: Navigation Recommendation
                if colregs.get("action_required"):
                    results["stages"]["4_navigation"] = {
                        "recommendation": "GIVE WAY",
                        "action": colregs.get("message"),
                        "vessels_to_avoid": colregs.get("give_way_to", [])
                    }
                else:
                    results["stages"]["4_navigation"] = {
                        "recommendation": "MAINTAIN COURSE",
                        "action": "No COLREGS conflicts detected"
                    }
            else:
                results["stages"]["3_yolo"]["status"] = "error"
                results["stages"]["3_yolo"]["error"] = yolo_result.get("error")
        else:
            results["stages"]["3_yolo"]["reason"] = "No edge anomalies or close objects detected"
            results["stages"]["4_navigation"] = {
                "recommendation": "MAINTAIN COURSE",
                "action": "Clear water ahead, no vessels detected"
            }
    else:
        results["stages"]["2_segmentation"] = {
            "status": "error",
            "error": seg_result.get("error")
        }
        return results
    
    # Overall status
    results["status"] = "success"
    results["summary"] = {
        "navigability": seg_result.get("navigability"),
        "yolo_triggered": should_run_yolo,
        "vessels_detected": results["stages"]["3_yolo"].get("detection_count", 0) if should_run_yolo else 0,
        "navigation_action": results["stages"].get("4_navigation", {}).get("recommendation", "UNKNOWN")
    }
    
    return results


@mcp.tool()
def capture_environment_simple(source: str = "auto") -> dict:
    """
    Capture an image without automatic analysis (legacy mode).
    Use capture_environment() with auto_analyze=False instead.
    
    Args:
        source: "auto" to select next image, or filename for specific image
    
    Returns:
        Capture status including filename and timestamp
    """
    return _capture_environment(source)


@mcp.tool()
def segment_navigable_water(wind_direction: float = 0.0) -> dict:
    """
    Run water segmentation on the captured image to identify navigable areas.
    
    Must call capture_environment() first to capture an image.
    Analyzes the image to find water vs obstacles/land, and estimates
    distances to non-navigable areas in 60 angular segments.
    
    Args:
        wind_direction: Current wind direction in degrees (0-360)
    
    Returns:
        Segmentation results including navigability status, distance summary,
        and closest obstacles by bearing
    """
    return _segment_navigable_water(wind_direction)


@mcp.tool()
@report_freshness(get_current_capture_status)
def check_for_obstacles() -> dict:
    """
    Analyze segmentation for sharp distance contrasts that may indicate vessels.
    Uses edge detection on the segmented distance data.
    Run segment_navigable_water() first.
    
    Returns:
        Edge analysis with YOLO trigger recommendation
    """
    status = get_current_capture_status()
    if status.get("status") != "segmented":
        return {
            "status": "error",
            "error": "No segmentation data. Run segment_navigable_water() first."
        }
    
    # Get the cached segmentation results
    seg_results = _segment_navigable_water()
    distances_raw = seg_results.get("distances_by_angle", {})
    
    # Convert string keys back to floats
    distances = {float(k): v for k, v in distances_raw.items()}
    
    return analyze_for_obstacles(distances)


@mcp.tool()
def list_available_images() -> dict:
    """
    List all images available for capture/analysis.
    
    Returns:
        List of available image filenames in the input directory
    """
    images = get_available_images()
    return {
        "count": len(images),
        "images": [img.name for img in images]
    }


# ===============================================================================
# Perception Tools - Vessel Detection (YOLO, RF-DETR, LLM Maritime)
# ===============================================================================

@mcp.tool()
def detect_vessels(image_path: str = "", confidence: float = 0.5) -> dict:
    """
    Run YOLO vessel detection on an image.
    
    Detects and classifies vessels according to COLREGS categories:
    - Power Driven Vessel, Sailing Vessel, Vessel Engaged In Fishing
    - Vessel Not Under Command, Vessel Restricted In Ability To Manoeuvre
    - Vessel Constrained By Draught, Seaplane, Non Vessel Object
    
    Args:
        image_path: Path to image. If empty, uses the last captured image.
        confidence: Detection confidence threshold (0-1, default 0.5)
    
    Returns:
        Detection results with vessel types, positions, and COLREGS summary
    """
    if image_path:
        return _detect_vessels(image_path, confidence_threshold=confidence, save_annotated=True)
    else:
        return _detect_vessels_from_capture()

@mcp.tool()
def detect_vessels_rfdetr(image_path: str = "", confidence: float = 0.5) -> dict:
    """
    Run RF-DETR vessel detection.
    Uses the most recently captured image if no path is provided.
    """
    if not image_path:
        from vision import _current_capture

        if _current_capture is None:
            return {
                "status": "error",
                "error": "No image captured. Run capture_environment first."
            }

        image_path = _current_capture["source_path"]

    return _detect_vessels_rfdetr(image_path, confidence)

@mcp.tool()
def detect_llm_maritime(image_path: str = "", confidence: float = 0.25) -> dict:
    """
    Run LLM Maritime vessel detection.
    Uses the most recently captured image if no path is provided.
    """
    if not image_path:
        from vision import _current_capture

        if _current_capture is None:
            return {
                "status": "error",
                "error": "No image captured. Run capture_environment first."
            }

        image_path = _current_capture["source_path"]

    return _detect_llm_maritime(image_path, confidence)

@mcp.tool()
def get_colregs_recommendation(vessel_type: str, bearing: float) -> dict:
    """
    Get COLREGS-compliant action recommendation for a vessel encounter.
    
    Args:
        vessel_type: Type of detected vessel (e.g., "Sailing Vessel")
        bearing: Relative bearing to vessel in degrees (-ve=port, +ve=starboard)
    
    Returns:
        Recommended action based on COLREGS rules
    """
    return get_colregs_action(vessel_type, bearing)


@mcp.tool()
def get_vessel_classes() -> dict:
    """
    Get all vessel classes that can be detected by YOLO.
    
    Returns:
        List of vessel classes with their COLREGS priorities
    """
    return {
        "classes": VESSEL_CLASSES,
        "priorities": COLREGS_PRIORITY,
        "note": "Higher priority = we should give way to them",
        "our_type": "Power Driven Vessel",
        "our_priority": 1
    }


# ===============================================================================
# Combined Perception Pipeline
# ===============================================================================

@mcp.tool()
def analyze_environment(
    trigger_yolo: bool = False,
    image_source: str = "auto", 
    run_llm_maritime: bool = True
) -> dict:
    """
    Full perception pipeline: capture, segment, detect edges, and optionally YOLO.
    
    This is a convenience function that runs the complete analysis:
    1. Captures environment image
    2. Segments navigable water
    3. Detects edges/anomalies
    4. If trigger_yolo=True or edges suggest vessels, runs YOLO detection
    
    Args:
        trigger_yolo: Force YOLO detection even if edges don't suggest vessels
    
    Returns:
        Combined results from all perception stages
    """
    results = {
        "timestamp": datetime.now().isoformat(),
        "stages": {}
    }
    
    # Stage 1: Capture
    capture = _capture_environment(image_source)
    results["stages"]["capture"] = capture
    
    if capture.get("status") != "captured":
        results["status"] = "error"
        results["error"] = "Capture failed"
        return results
    
    # Stage 2: Segmentation
    segmentation = _segment_navigable_water()
    results["stages"]["segmentation"] = {
        "status": segmentation.get("status"),
        "navigability": segmentation.get("navigability"),
        "summary": segmentation.get("summary"),
        "closest_obstacles": segmentation.get("closest_obstacles")
    }
    
    # Stage 3: Edge Detection
    distances_raw = segmentation.get("distances_by_angle", {})
    distances = {float(k): v for k, v in distances_raw.items()}
    obstacles = analyze_for_obstacles(distances)
    results["stages"]["edge_detection"] = obstacles
    
   
    # Stage 4: RF-DETR Vessel Detection
    rfdetr_result = detect_vessels_rfdetr()
    
    results["stages"]["rfdetr"] = {
        "status": rfdetr_result.get("status"),
        "detection_count": rfdetr_result.get("detection_count"),
        "detections": rfdetr_result.get("detections"),
        "error": rfdetr_result.get("error")
    }

    # Stage 5: LLM Maritime Vessel Detection
     # Stage 5: LLM Maritime Vessel Detection
    if run_llm_maritime:
        llm_result = detect_llm_maritime()
        results["stages"]["llm_maritime"] = {
            "status": llm_result.get("status"),
            "frame_count": llm_result.get("frame_count"),
            "detection_count": llm_result.get("detection_count"),
            "frames": llm_result.get("frames"),
            "error": llm_result.get("error")
        }
    else:
        results["stages"]["llm_maritime"] = {
            "status": "skipped",
            "reason": "Using existing full-video tracking results"
        }

    # Stage 6: YOLO (conditional)
    should_run_yolo = trigger_yolo or obstacles.get("should_invoke_yolo", False)
    
    if should_run_yolo:
        yolo_result = _detect_vessels_from_capture()
        results["stages"]["yolo"] = {
            "status": yolo_result.get("status"),
            "detection_count": yolo_result.get("detection_count"),
            "detections": yolo_result.get("detections"),
            "colregs_summary": yolo_result.get("colregs_summary")
        }
        results["yolo_triggered"] = True
    else:
        results["yolo_triggered"] = False
        results["yolo_reason"] = "No edge anomalies detected"
    
    # Overall status
    results["status"] = "success"
    results["navigability"] = segmentation.get("navigability")
    
    return results


@mcp.tool()
@report_freshness(get_current_capture_status)
def check_water_ahead(distance_meters: float = 50.0) -> dict:
    """
    Quick check if there is navigable water ahead.
    For detailed analysis, use analyze_environment().
    
    Args:
        distance_meters: How far ahead to check (default 50m)
    
    Returns:
        Dictionary with navigable status and any obstacles detected
    """
    status = get_current_capture_status()
    if status.get("status") == "segmented":
        results = _segment_navigable_water()
        summary = results.get("summary", {})
        min_dist_ft = summary.get("min_distance_ft", 0)
        min_dist_m = min_dist_ft * 0.3048
        
        return {
            "navigable": min_dist_m > distance_meters,
            "distance_checked": distance_meters,
            "closest_obstacle_m": round(min_dist_m, 1),
            "navigability": results.get("navigability", "UNKNOWN"),
            "source": "segmentation_model"
        }
    
    # Fall back to simulation if no capture
    return {
        "navigable": True,
        "distance_checked": distance_meters,
        "source": "simulated",
        "note": "Run capture_environment() for real analysis"
    }


# ===============================================================================
# Path Planning Tools (simulate NetworkX graph)
# ===============================================================================

@mcp.tool()
def get_waypoints() -> list:
    """
    Get all waypoints in the current navigation plan.
    Returns list of waypoints with coordinates and names.
    """
    return waypoints


@mcp.tool()
def get_next_waypoint() -> dict:
    """
    Get the next waypoint to navigate to.
    Returns waypoint details and distance/bearing from current position.
    """
    if not waypoints:
        return {"error": "No waypoints in plan"}
    
    wp = waypoints[0]
    dlat = wp["lat"] - vessel_state["latitude"]
    dlon = wp["lon"] - vessel_state["longitude"]
    distance_nm = math.sqrt(dlat**2 + dlon**2) * 60
    bearing = math.degrees(math.atan2(dlon, dlat)) % 360
    
    return {
        "waypoint": wp,
        "distance_nm": round(distance_nm, 2),
        "bearing": round(bearing, 1),
        "heading_correction": round(bearing - vessel_state["heading"], 1)
    }


@mcp.tool()
def query_path(start_wp: str, end_wp: str) -> dict:
    """
    Query the navigation graph for a path between two waypoints.
    
    Args:
        start_wp: Starting waypoint ID (e.g., 'WP1')
        end_wp: Ending waypoint ID (e.g., 'WP3')
    
    Returns:
        Path information including waypoints and total distance
    """
    wp_ids = [w["id"] for w in waypoints]
    
    if start_wp not in wp_ids or end_wp not in wp_ids:
        return {"error": f"Waypoint not found. Available: {wp_ids}"}
    
    start_idx = wp_ids.index(start_wp)
    end_idx = wp_ids.index(end_wp)
    
    if start_idx <= end_idx:
        path = waypoints[start_idx:end_idx+1]
    else:
        path = waypoints[end_idx:start_idx+1][::-1]
    
    return {
        "path": path,
        "num_waypoints": len(path),
        "estimated_distance_nm": round(len(path) * 0.3, 2),
        "estimated_time_minutes": round(len(path) * 0.3 / vessel_state["speed"] * 60, 1)
    }


# ===============================================================================
# COLREGS Tools
# ===============================================================================

@mcp.tool()
@report_freshness(get_current_capture_status)
def check_colregs_situation() -> dict:
    """
    Analyze the current situation for COLREGS compliance.
    Uses YOLO detections if available, otherwise provides guidance.
    """
    status = get_current_capture_status()
    
    # Check if we have YOLO results
    if status.get("status") not in ("ready", "segmented"):
        return {
            "status": "no_capture",
            "recommendation": "Run analyze_environment() to detect vessels",
            "general_guidance": {
                "rule_5": "Maintain proper lookout at all times",
                "rule_6": "Proceed at safe speed",
                "rule_7": "Use all available means to determine risk of collision"
            }
        }
    
    # Run YOLO to get vessel detections
    yolo_result = _detect_vessels_from_capture()
    
    if yolo_result.get("status") != "success":
        return {
            "status": "detection_failed",
            "error": yolo_result.get("error"),
            "recommendation": "Maintain visual lookout"
        }
    
    detections = yolo_result.get("detections", [])

    # Segmentation is cached per capture by analyze_environment(); reuse it so
    # a DANGER reading is never overridden by an empty YOLO result.
    try:
        segmentation = _segment_navigable_water()
    except Exception as e:  # keep COLREGS check working if segmentation fails
        segmentation = {"status": "error", "error": str(e)}

    fused = fuse_colregs(detections, segmentation, get_colregs_action)

    recommendations = []
    for a in fused["actions"]:
        urgent = a["action"] in ("GIVE_WAY", "ALTER_STARBOARD", "AVOID_OBSTACLE", "CAUTION")
        recommendations.append({
            "vessel": a["vessel_type"],
            "bearing": a["relative_bearing"],
            "action": a["action"],
            "rule": a["rule"],
            "urgency": ("immediate" if fused["risk_level"] == "high" else "monitor") if urgent else "none",
        })

    return {
        "status": "analyzed",
        "risk_level": fused["risk_level"],
        "detection_count": len(detections),
        "action_required": fused["action_required"],
        "overall_action": fused["overall_action"],
        "summary": fused["summary"],
        "hazard_sources": fused["hazard_sources"],
        "segmentation_navigability": segmentation.get("navigability"),
        "recommendations": recommendations
    }


# ===============================================================================
# System Tools
# ===============================================================================

@mcp.tool()
def get_system_status() -> dict:
    """
    Get the status of all onboard systems.
    Returns health status of sensors, compute, and navigation systems.
    """
    import torch
    
    return {
        "timestamp": datetime.now().isoformat(),
        "compute": {
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "power_mode": "15W (estimated)"
        },
        "sensors": {
            "camera": "simulated",
            "gps": "simulated",
            "compass": "simulated"
        },
        "models": {
            "segmentation": "U-Net (ResNet34)",
            "vessel_detection": "YOLO (8 classes)",
            "llm": "FunctionGemma (Ollama)"
        },
        "camera_fov": f"{CAMERA_FOV_DEGREES}°"
    }


@mcp.tool()
def log_event(event_type: str, message: str) -> dict:
    """
    Log a navigation event for the ship's log.
    
    Args:
        event_type: Type of event (e.g., 'navigation', 'colregs', 'system', 'alert')
        message: Description of the event
    
    Returns:
        Confirmation of logged event
    """
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "position": f"{vessel_state['latitude']:.4f}, {vessel_state['longitude']:.4f}",
        "heading": vessel_state["heading"],
        "speed": vessel_state["speed"],
        "event_type": event_type,
        "message": message
    }
    
    print(f"[LOG] {log_entry}")
    return {"status": "logged", "entry": log_entry}


@mcp.tool()
def preload_models() -> dict:
    """
    Pre-load all ML models to warm up the GPU.
    Call this at startup to reduce first-inference latency.
    
    Returns:
        Load status for each model
    """
    results = {}
    
    # Load segmentation model
    try:
        seg_status = preload_segmentation_model()
        results["segmentation"] = seg_status
    except Exception as e:
        results["segmentation"] = {"status": "error", "error": str(e)}
    
    # Load YOLO model
    try:
        yolo_status = preload_yolo_model()
        results["yolo"] = yolo_status
    except Exception as e:
        results["yolo"] = {"status": "error", "error": str(e)}
    
    results["timestamp"] = datetime.now().isoformat()
    return results


# ===============================================================================
# Run the server
# ===============================================================================

if __name__ == "__main__":
    print("Starting Maritime MCP Server...")
    print("=" * 60)
    print("Tools available:")
    for tool in mcp._tool_manager._tools.values():
        desc = tool.description.split('\n')[0][:55]
        print(f"  - {tool.name}: {desc}...")
    print("=" * 60)
    print("\nServer running on stdio transport")
    mcp.run()
