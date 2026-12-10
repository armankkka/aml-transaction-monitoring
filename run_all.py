"""Run the full pipeline: generate data -> detect -> build dashboards."""
import runpy, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
for step in ["generate_data.py", "detect.py", "build_dashboard.py"]:
    print(f"\n=== {step} ===")
    runpy.run_path(os.path.join(HERE, "src", step), run_name="__main__")
