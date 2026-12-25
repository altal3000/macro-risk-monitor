import os
import sys
from pathlib import Path

# Dummy credentials, set before src loads .env — tests can never reach the real bucket
os.environ["AWS_ACCESS_KEY_ID"] = "testing"
os.environ["AWS_SECRET_ACCESS_KEY"] = "testing"
os.environ["AWS_DEFAULT_REGION"] = "eu-central-1"

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
