"""One command for the whole pipeline: raw files in data/raw -> every file in outputs/.

    python run_pipeline.py                 # all stages (about 15 minutes on 2 CPU cores)
    python run_pipeline.py --stage clean   # one stage: clean | anomalies | backtest | final | calibrate | post
    python run_pipeline.py --skip-backtest # reuse the existing backtest (faster rerun)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from celeris import anomalies, clean, final, forecast, postprocess  # noqa: E402

STAGES = ["clean", "anomalies", "backtest", "final", "calibrate", "post"]
ALL = ["clean", "anomalies", "backtest", "final", "post"]  # final includes calibrate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--skip-backtest", action="store_true")
    a = ap.parse_args()
    todo = [a.stage] if a.stage else [s for s in ALL if not (a.skip_backtest and s == "backtest")]
    t0 = time.time()
    for s in todo:
        t = time.time()
        print(f"[{s}] running")
        if s == "clean":
            r = clean.run()["summary"]
            print(f"  {r['train_rows_raw']:,} raw rows -> {r['train_rows_after_dedup']:,}; revenue reconciles "
                  f"{r['revenue_reconciles_pct_before']}% -> {r['revenue_reconciles_pct_after']}%")
        elif s == "anomalies":
            g, R = anomalies.run()
            print(f"  anomaly register: {len(R):,} rows")
        elif s == "backtest":
            bt, met = forecast.run_backtest()
            o = met[met.segment == "overall"].set_index("model").wape
            print("  WAPE: " + ", ".join(f"{m} {o[m]:.1%}" for m in ["ma12", "snaive", "cycle_rules", "lgbm_rules"]))
        elif s == "final":
            final.run()
        elif s == "calibrate":
            import json
            cal = final.quantile_calibration(forecast.load_panel())
            (final.C.OUT / "quantile_calibration.json").write_text(json.dumps(cal, indent=1))
        elif s == "post":
            fc, summ = postprocess.run()
            print(f"  submission.csv: {summ['rows']:,} rows, {summ['units_19m']:,} units over 19 months")
        print(f"[{s}] done in {time.time() - t:.0f}s")
    print(f"pipeline finished in {(time.time() - t0) / 60:.1f} min. Dashboard: streamlit run app/Home.py")


if __name__ == "__main__":
    main()
