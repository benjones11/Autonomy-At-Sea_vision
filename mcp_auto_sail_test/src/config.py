# Maritime MCP Server Configuration

# Ollama settings
OLLAMA_HOST = "http://localhost:11434"
MODEL_NAME = "qwen2.5:3b"  # Updated by pull_models.sh

# MCP Server settings
MCP_HOST = "0.0.0.0"
MCP_PORT = 8000

# Helm safety limits (helm_guard.py). Each can be overridden by an env var of the same name.
MAX_TURN_PER_COMMAND_DEG = 45.0  # largest heading change one set_heading call may make
MAX_SPEED_CHANGE_KN = 3.0  # largest speed change one set_speed call may make
MAX_SPEED_KN = 15.0  # top speed

# Simulated sensor defaults (for testing without real hardware)
DEFAULT_LATITUDE = 37.8044  # San Francisco Bay
DEFAULT_LONGITUDE = -122.2712
DEFAULT_HEADING = 45.0  # degrees
DEFAULT_SPEED = 5.0  # knots
