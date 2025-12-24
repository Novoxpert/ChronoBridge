#!/usr/bin/env python3
"""
features_service.py
-------------------
Builds features from Redis.

Modes:
  - train:          full rebuild (includes normalizer + meta)
  - finetune:       incremental build (reuse existing normalizer/meta)
  - inference:      build features for inference only (produces online_test.parquet)
  - bridge:         build features for ChronobBridge only
  - synchronize:    build synced features for ChronobBridge and NeuralFusionCore 
  - backtesting:    build features for back testing the models
  - future_testing: build features for forward-looking in live tesing
  - time:           select data by start_time/end_time for any mode

Examples:
  python features_service.py --mode train --history_days 30 --val_frac 0.2
  python features_service.py --mode finetune --latest_hours 24
  python features_service.py --mode inference --latest_hours 4
  python features_service.py --mode synchronize --latest_hours 4
  python features_service.py --mode train --start_time "2025-10-01T00:00" --end_time "2025-10-02T00:00"

Author: Elham Esmaeilnia(elham.e.shirvani@gmail.com)
Updated: 2025 Nov 12
"""

import argparse, logging, os, json, sys, pickle, zlib
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
import time
from dotenv import load_dotenv

load_dotenv()

# --- Universal import fix (works standalone or as submodule) ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
CHRONO_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
PARENT = os.path.basename(os.path.dirname(CHRONO_DIR))

if PARENT == "apps":  # running inside AlphaFusionNet/apps/
    ROOT = os.path.abspath(os.path.join(CHRONO_DIR, "..", ".."))
    sys.path.insert(0, ROOT)
else:  # running as standalone ChronoBridge repo
    sys.path.insert(0, CHRONO_DIR)
try:
    from apps.ChronoBridge.config import Paths, FeatureCfg, NewsCfg, MarketCfg, RedisCfg
    from apps.ChronoBridge.lib import features as F, news as N
    from apps.ChronoBridge.lib.redis_utils import empty_current_database, load_ohlcv_from_redis, load_news_range_from_redis
except ImportError:
    from ..config import Paths, FeatureCfg, NewsCfg, MarketCfg, RedisCfg
    from ..lib import features as F, news as N
    from ..lib.redis_utils import empty_current_database, load_ohlcv_from_redis, load_news_range_from_redis

P = Paths(); FC = FeatureCfg(); NC = NewsCfg(); MC = MarketCfg(); RE = RedisCfg()
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')


# ----------------------------------------------------------------------
def make_features_from_redis(start_time=None, end_time=None, no_news_vec=None, mode="train"):
    """Fetch OHLCV + News (chunked) and build merged feature table — compatible with old format."""
    
    # ----------------------- OHLCV -----------------------
    symbols = [f"{s}" for s in MC.symbols_usdt]
    ohlcv_dict = load_ohlcv_from_redis(symbols, start_time=start_time, end_time=end_time)

    per_asset = []
    for sym, df3m in ohlcv_dict.items():
        if df3m is None or df3m.empty:
            continue
        
        per_asset.append(
            F.add_targets_and_features(
                df3m, FC.horizon_steps, FC.seq_len, None, sym, mode
            )
        )

    if not per_asset:
        logging.warning("No OHLCV data available in Redis.")
        return pd.DataFrame(), pd.DataFrame(), None

    merged = F.merge_assets(per_asset)

    # ----------------------- Ensure missing OHLCV cols -----------------------
    for sym in MC.symbols_usdt:
        if mode == "bridge":
            cols_needed = [f"{sym}_{c}" for c in
                           ["open","high","low","close","volume",
                            "prev_return","prev_volatility",
                            "return","volatility","target_return"]]
        else:
            cols_needed = [f"{sym}_{c}" for c in
                           ["close","volume",
                            "prev_return","prev_volatility",
                            "return","volatility","target_return"]]

        for c in cols_needed:
            if c not in merged.columns:
                merged[c] = 0.0

    # ----------------------- Time features -----------------------
    tcols = F.make_time_cols(merged)
    merged = pd.concat([merged, tcols], axis=1)

    # ----------------------- NEWS (chunked) -----------------------
    df_news = load_news_range_from_redis(start_time, end_time)

    if df_news is not None and not df_news.empty:

        # same behaviour as old version: require ticker columns
        df_news = N.add_onehot_columns(df_news, MC.symbols_usdt)

        # ---- embeddings ----
        if 'content' in df_news.columns and df_news['content'].notna().any():
            tok, mdl, device, max_len = N.load_text_encoder(NC.model_path)
            df_news['embedding'] = [
                e for e in N.embed_texts(
                    df_news['content'].to_list(),
                    tok, mdl, device, max_len,
                    NC.pooling, NC.batch_size
                )
            ]
            df_news['news_count'] = 1

            if no_news_vec is None:
                no_news_vec = N.embed_texts(
                    [NC.no_news_token], tok, mdl, device,
                    max_len, NC.pooling, batch_size=1
                )[0]

        else:
            # --- exact old behavior: use static vector ---
            if no_news_vec is None:
                logging.warning("No no_news_vec supplied; using zeros.")
                no_news_vec = np.zeros(NC.embedding_dim, dtype=np.float32)

            df_news["embedding"] = [no_news_vec for _ in range(len(df_news))]
            df_news["news_count"] = 1

        # ---- resample ----
        news_3m = N.resample_news_3m(
            df_news[['releasedAt', 'embedding', 'news_count'] +
                    [s for s in MC.symbols_usdt]].copy(),
            np.asarray(no_news_vec),
            rule=NC.rule
        )

        merged = F.attach_news(merged, news_3m)

    # ----------------------- Ensure embedding column -----------------------
    if no_news_vec is None:
        no_news_vec = np.zeros(NC.embedding_dim, dtype=np.float32)

    if "embedding" in merged.columns:
        merged["embedding"] = merged["embedding"].apply(
            lambda x: no_news_vec if (x is None or (isinstance(x, float) and np.isnan(x))) else x
        )

    if "news_count" in merged.columns:
        merged["news_count"] = pd.to_numeric(merged["news_count"], errors="coerce").fillna(0).astype(np.int32)

    # ----------------------- Fill NA except embeddings -----------------------
    non_embed = [c for c in merged.columns if c != "embedding"]
    merged[non_embed] = merged[non_embed].fillna(0.0)

    return merged, df_news, no_news_vec

# ----------------------------------------------------------------------
def time_split_and_save(merged, val_frac=0.2, mode="train"):
    """Split dataset into train/val and normalize depending on mode."""
    os.makedirs(P.processed_dir, exist_ok=True)

    # determine columns
    all_cols = [c for c in merged.columns if any(
        c.endswith(x) for x in ['close', 'volume', 'prev_return', 'prev_volatility', 'return', 'volatility']
    )]
    feat_cols = [c for c in all_cols if (('return' not in c) or ('prev_return' in c))]
    feat_cols = [c for c in feat_cols if (('volatility' not in c) or ('prev_volatility' in c))]
    stock_list = [s for s in MC.symbols_usdt]
    count_cols = [c for c in merged.columns if c in [s for s in MC.symbols_usdt]]
    data_stamp_cols = ['month', 'day', 'weekday', 'hour', 'minute']
    merged = merged.sort_values("dateTime").reset_index(drop=True)
    for c in [c for c in merged.columns if c.endswith(("return", "volatility", "close", "volume","open","high","low"))]:
        merged[c] = pd.to_numeric(merged[c], errors='coerce').fillna(0.0)

    n = len(merged)
    n_tr = int((1.0 - val_frac) * n)
    split_idx = (range(0, n_tr), range(n_tr, n), [])
  
    # --- Mode-specific normalization ---
    if mode == "train":
        logging.info("Mode: TRAIN → Fitting new normalizer...")
        df_tr, df_va, df_te, stats = F.normalize_train_val_test_stream(
            merged.fillna(0),
            feature_cols=feat_cols,
            split_idx=split_idx,
            save_path=P.normalizer_pkl
        )
        with open(os.path.join(P.processed_dir, 'meta.json'), 'w') as f:
            json.dump({'feature_cols': feat_cols, 'stock_list': stock_list, 'count_cols': count_cols, 'data_stamp_cols': data_stamp_cols}, f)
        df_tr.to_parquet(os.path.join(P.processed_dir, 'train.parquet'), index=False)
        df_va.to_parquet(os.path.join(P.processed_dir, 'val.parquet'), index=False)

    elif mode == "finetune":
        logging.info("Mode: FINETUNE → Reusing existing normalizer...")
        merged_norm = F.apply_existing_normalizer(
            df=merged.fillna(0),
            feature_cols=feat_cols,
            normalizer_path=P.normalizer_pkl
        )
        df_tr = merged_norm.iloc[:n_tr].reset_index(drop=True)
        df_va = merged_norm.iloc[n_tr:].reset_index(drop=True)
        df_te = pd.DataFrame()
        df_tr.to_parquet(os.path.join(P.processed_dir, 'finetune_train.parquet'), index=False)
        df_va.to_parquet(os.path.join(P.processed_dir, 'finetune_val.parquet'), index=False)
        logging.info("Saved finetune train/val parquet files.")

    elif mode == "backtesting":
        logging.info("Mode: BACK_TESTING → Fitting new normalizer...")
        n = len(merged)
        val_frac = 0.2
        test_frac = 0.1
        n_tr = int((1.0 - val_frac - test_frac) * n)
        n_va = int(val_frac * n)
        n_te = n - n_tr - n_va
        split_idx = (range(0, n_tr), range(n_tr, n_tr + n_va), range(n_tr + n_va, n))
        df_tr, df_va, df_te, stats = F.normalize_train_val_test_stream(
            merged.fillna(0),
            feature_cols=feat_cols,
            split_idx=split_idx,
            save_path=P.normalizer_backtesting_pkl
        )
        with open(os.path.join(P.processed_backtesting_dir, 'meta.json'), 'w') as f:
            json.dump({'feature_cols': feat_cols, 'stock_list': stock_list, 'count_cols': count_cols, 'data_stamp_cols': data_stamp_cols}, f)
        df_tr.to_parquet(os.path.join(P.processed_backtesting_dir, 'backtesting_train.parquet'), index=False)
        df_va.to_parquet(os.path.join(P.processed_backtesting_dir, 'backtesting_val.parquet'), index=False)
        df_te.to_parquet(os.path.join(P.processed_backtesting_dir, 'backtesting_test.parquet'), index=False)

    elif mode == "inference":
        logging.info("Mode: INFERENCE → Reusing existing normalizer...")
        merged_norm = F.apply_existing_normalizer(
            df=merged.fillna(0),
            feature_cols=feat_cols,
            normalizer_path=P.normalizer_pkl
        )
        online_path = os.path.join(P.processed_dir, "online_test.parquet")
        merged_norm.to_parquet(online_path, index=False)
        logging.info(f"Saved inference parquet file: {online_path}")

    elif mode == "future_testing":
        logging.info("Mode: Future testing→ Reusing existing normalizer...")
        merged_not_norm = merged.fillna(0).copy()
        keep = {'dateTime','_open','_high','_low','_close','_volume','_prev_return','_prev_volatility',
        '_return','_volatility','_target_return','t3'}
        filtered_cols = [col for col in merged_not_norm.columns 
                 if (col in keep or any(col.endswith(k) for k in keep)) 
                 and col != 'embedding']
        merged_not_norm = merged_not_norm[filtered_cols]
        merged = merged.drop(columns=[col for col in merged.columns if col.endswith(("open", "high", "low"))])
        merged_norm = F.apply_existing_normalizer(
            df=merged.fillna(0),
            feature_cols=feat_cols,
            normalizer_path=P.normalizer_pkl
        )
        keep = {'dateTime','_close','_volume','_prev_return','_prev_volatility','_return','_volatility','_target_return','t3'}
        filtered_cols = [col for col in merged_norm.columns 
                 if (col in keep or any(col.endswith(k) for k in keep)) 
                 and col != 'embedding']
        merged_norm = merged_norm[filtered_cols]
        online_metric_path = os.path.join(P.processed_dir, "online_metric.parquet")
        merged_norm.to_parquet(online_metric_path, index=False)
        logging.info(f"Saved metric parquet file: {online_metric_path}")
        online_metric_not_norm_path = os.path.join(P.processed_dir, "online_metric_not_norm.parquet")
        merged_not_norm.to_parquet(online_metric_not_norm_path, index=False)
        logging.info(f"Saved metric parquet file: {online_metric_not_norm_path}")

    elif mode == "bridge":
        logging.info("Mode: BRIDGE → Reusing existing normalizer...")
        merged_not_norm = merged.fillna(0).copy()
        merged = merged.drop(columns=[col for col in merged.columns if col.endswith(("open", "high", "low"))])
        merged_norm = F.apply_existing_normalizer(
            df=merged.fillna(0),
            feature_cols=feat_cols,
            normalizer_path=P.normalizer_pkl
        )
        online_bridge_path = os.path.join(P.processed_dir, "online_bridge.parquet")
        merged_norm.to_parquet(online_bridge_path, index=False)
        logging.info(f"Saved bridge parquet file: {online_bridge_path}")
        online_bridge_not_norm_path = os.path.join(P.processed_dir, "online_bridge_not_norm.parquet")
        merged_not_norm.to_parquet(online_bridge_not_norm_path, index=False)
        logging.info(f"Saved bridge parquet file: {online_bridge_not_norm_path}")

    elif mode == "synchronize":
        logging.info("Mode: synchronize → Reusing existing normalizer...")
        merged_not_norm = merged.fillna(0).copy()
        merged = merged.drop(columns=[col for col in merged.columns if col.endswith(("open", "high", "low"))])
        merged_norm = F.apply_existing_normalizer(
            df=merged.fillna(0),
            feature_cols=feat_cols,
            normalizer_path=P.normalizer_pkl
        )
        online_path = os.path.join(P.processed_dir, "online_test.parquet")
        merged_norm.to_parquet(online_path, index=False)
        logging.info(f"Saved inference parquet file: {online_path}")
        online_bridge_path = os.path.join(P.processed_dir, "online_bridge.parquet")
        merged_norm.to_parquet(online_bridge_path, index=False)
        logging.info(f"Saved bridge parquet file: {online_bridge_path}")
        online_bridge_not_norm_path = os.path.join(P.processed_dir, "online_bridge_not_norm.parquet")
        merged_not_norm.to_parquet(online_bridge_not_norm_path, index=False)
        logging.info(f"Saved bridge parquet file: {online_bridge_not_norm_path}")

    else:
        logging.error(f"Mode {mode} not recognized.")

# ----------------------------------------------------------------------
def parse_time_args(start_time_str, end_time_str):
    start_time, end_time = None, None
    if start_time_str:
        start_time = pd.to_datetime(start_time_str)
    if end_time_str:
        end_time = pd.to_datetime(end_time_str)
    return start_time, end_time

# ----------------------------------------------------------------------
def main():
    start_service_time = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="train", choices=["train", "finetune", "inference", "bridge", "synchronize", "backtesting", "future_testing"])
    parser.add_argument("--latest_hours", type=int, default=None)
    parser.add_argument("--history_days", type=int, default=None)
    parser.add_argument("--start_time", type=str, default=None)
    parser.add_argument("--end_time", type=str, default=None)
    parser.add_argument("--val_frac", type=float, default=0.2)
    args = parser.parse_args()

    # compute start/end time based on latest_hours or history_days if not explicitly provided
    start_time, end_time = parse_time_args(args.start_time, args.end_time)
    if args.latest_hours is not None:
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(hours=args.latest_hours)
    elif args.history_days is not None:
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(days=args.history_days)

    logging.info(f"Running feature builder in {args.mode.upper()} mode from {start_time} to {end_time}...")
    merged, df_news, no_news_vec = make_features_from_redis(start_time=start_time, end_time=end_time , mode=args.mode)
    if merged.empty:
        logging.error("No merged features created. Exiting.")
        return

    time_split_and_save(merged, val_frac=args.val_frac, mode=args.mode)
    end_service_time = time.time()
    try:
        if empty_current_database()=="ok":
            logging.info("redis databse is empty now.")
    except Exception as e:
        logging.debug("Could not empty redis database: %s", e)
    print(f"Time elapsed for features service: {end_service_time - start_service_time:.2f} seconds")

if __name__ == "__main__":
    main()
