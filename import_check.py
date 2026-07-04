"""Simple import validation script for the workspace."""
import importlib
import sys

checks = {
    'third_party': [
        'streamlit',
        'streamlit_drawable_canvas',
        'numpy',
        'pandas',
        'cv2',
        'PIL',
        'scipy',
    ],
    'local': [
        'src.preprocessing',
        'src.validation',
        'src.dataset',
        'src.visualization',
        'src.utils',
        'app',
    ],
}

results = {}

for name in checks['third_party']:
    try:
        importlib.import_module(name)
        results[name] = 'ok'
    except Exception as e:
        results[name] = f'ERROR: {type(e).__name__}: {e}'

for name in checks['local']:
    try:
        importlib.import_module(name)
        results[name] = 'ok'
    except Exception as e:
        results[name] = f'ERROR: {type(e).__name__}: {e}'

print('IMPORT_CHECK_RESULTS')
for k, v in results.items():
    print(f"{k}: {v}")

# Exit non-zero if any import failed
failed = [v for v in results.values() if not v == 'ok']
if failed:
    sys.exit(2)
