"""API 이미지는 requirements.txt만 설치한다. 모델 의존(numpy, pandas, scipy)이 API 가져오기에 섞이면 컨테이너가 뜨지 않는다."""
import subprocess
import sys
from pathlib import Path

HEAVY = ("numpy", "pandas", "scipy", "shapely", "pyarrow")


def test_the_api_imports_without_the_model_libraries():
    code = (
        "import sys\n"
        "import app.main\n"
        f"heavy = [m for m in {HEAVY!r} if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert done.returncode == 0, done.stderr
