#!/usr/bin/env python3
"""Temporal multi-output linear epsilon-SVR. Run with --help.
Requires Python 3.10+, PyTorch, numpy, pandas, scikit-learn and mne.
One raw context per gap. Independent outputs share one CV grid choice per ratio.
Use a distinct output directory when changing the experiment. Do not launch two
jobs for the same percentage in the same directory. Keep _cache for resuming.
"""
import argparse, json, hashlib, time, math, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DEFAULT_DATA_DIR="/projectnb/ec500wc/projects/jli21_rkyang/EEG_split"
DEFAULT_OUT="/projectnb/ec500wc/projects/jli21_rkyang/EC503_result/exp2/svr"

def resolve_device(requested="auto"):
    """Select CUDA when available; otherwise use CPU."""
    selected = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    if selected == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA GPU.")
    print(f"Compute device: {selected}")
    if selected == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    return torch.device(selected)


def clean_filename(subject, center):
    return f"s{int(subject):03d}_ch{center}_clean-epo.fif"


def read_one_epoch(path):
    import mne
    epochs = mne.read_epochs(str(path), preload=True, verbose="ERROR")
    if len(epochs) != 1:
        raise ValueError(
            f"{path} contains {len(epochs)} epochs; expected exactly one."
        )
    return list(epochs.ch_names), epochs.get_data()[0].astype(np.float32, copy=False)


def load_metadata(data_dir, metadata_csv=None):
    csv_path = Path(metadata_csv) if metadata_csv else Path(data_dir) / "missing_segments.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing-segment CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {
        "subject", "center", "percentage", "start_sample",
        "stop_sample_exclusive", "output_file"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")
    df["subject"] = df["subject"].astype(int)
    df["percentage"] = df["percentage"].astype(int)
    df["start_sample"] = df["start_sample"].astype(int)
    df["stop_sample_exclusive"] = df["stop_sample_exclusive"].astype(int)
    duplicated = df.duplicated(["subject", "center", "percentage"], keep=False)
    if duplicated.any():
        examples = df.loc[duplicated, ["subject", "center", "percentage"]].head()
        raise ValueError(f"Duplicate subject/center/percentage metadata rows:\n{examples}")
    return df.sort_values(["subject", "center", "percentage"]).reset_index(drop=True)


def build_records(data_dir, metadata, reference_fraction=0.25,
                  verify_neighbors=True, tolerance=1e-12):

    if not (0.0 < reference_fraction <= 1.0):
        raise ValueError("reference_fraction must be in (0, 1].")

    data_dir = Path(data_dir)
    index = {}
    for p in data_dir.rglob("*.fif"):
        index.setdefault(p.name, []).append(p)
    def find_unique_file(root, name):
        path = root / name
        if path.is_file() and path.resolve().is_relative_to(root):
            return path
        hits = index.get(Path(name).name, [])
        if len(hits) != 1:
            raise ValueError(f"Expected one match for {name}, found {len(hits)}")
        return hits[0]
    records = []
    recording_lengths = set()

    for row in metadata.itertuples(index=False):
        subject = int(row.subject)
        center = str(row.center)
        start, stop = int(row.start_sample), int(row.stop_sample_exclusive)
        masked_path = find_unique_file(data_dir, str(row.output_file))
        clean_path = find_unique_file(data_dir, clean_filename(subject, center))
        masked_names, masked = read_one_epoch(masked_path)
        clean_names, clean = read_one_epoch(clean_path)

        if masked.shape != clean.shape or masked_names != clean_names:
            raise ValueError(f"Masked/clean shape or channel order mismatch: {masked_path.name}")
        if masked.shape[0] != 7 or masked_names[0] != center:
            raise ValueError(f"Expected seven channels with center channel first: {masked_path.name}")
        if not (0 <= start < stop <= masked.shape[1]):
            raise ValueError(f"Invalid interval [{start}, {stop}) in {masked_path.name}")
        if verify_neighbors and not np.allclose(
            masked[1:7], clean[1:7], rtol=1e-7, atol=tolerance, equal_nan=False
        ):
            raise ValueError(f"Neighbor channels changed in {masked_path.name}")

        n_samples = int(masked.shape[1])
        recording_lengths.add(n_samples)
        reference_budget = max(1, int(np.round(reference_fraction * n_samples)))
        left_target = reference_budget // 2
        right_target = reference_budget - left_target
        available_left = start
        available_right = n_samples - stop

        # First allocate the ideal 50/50 split.
        actual_left = min(left_target, available_left)
        actual_right = min(right_target, available_right)

        # Transfer any unused budget to the opposite side.
        remaining = reference_budget - actual_left - actual_right
        extra_left = min(remaining, available_left - actual_left)
        actual_left += extra_left
        remaining -= extra_left
        extra_right = min(remaining, available_right - actual_right)
        actual_right += extra_right
        remaining -= extra_right

        # If the entire intact recording is shorter than the requested reference,
        # use all available samples and pad the unused feature slots with zeros.
        actual_total = actual_left + actual_right
        if actual_total < 1:
            raise ValueError(f"No intact temporal reference samples around gap: {masked_path.name}")

        y = clean[0, start:stop].copy()
        gap_len = stop - start
        left_raw = masked[0, start - actual_left:start] if actual_left else np.empty(0, dtype=masked.dtype)
        right_raw = masked[0, stop:stop + actual_right] if actual_right else np.empty(0, dtype=masked.dtype)

        if actual_left and not np.allclose(
            left_raw, clean[0, start - actual_left:start], rtol=1e-7, atol=tolerance
        ):
            raise ValueError(f"Left temporal context is not intact: {masked_path.name}")
        if actual_right and not np.allclose(
            right_raw, clean[0, stop:stop + actual_right], rtol=1e-7, atol=tolerance
        ):
            raise ValueError(f"Right temporal context is not intact: {masked_path.name}")

        # Left: farthest-to-gap. Right: nearest-to-farthest.
        context_vector = np.concatenate([left_raw, right_raw]).astype(np.float64, copy=False)
        if len(context_vector) < reference_budget:
            context_vector = np.pad(
                context_vector, (0, reference_budget - len(context_vector)),
                mode="constant", constant_values=0.0
            )
        elif len(context_vector) > reference_budget:
            raise RuntimeError("Internal error: context exceeds the reference budget.")

        available_fraction = actual_total / float(reference_budget)
        X = context_vector
        records.append({
            "subject": subject,
            "center": center,
            "percentage": int(row.percentage),
            "start": start,
            "stop": stop,
            "output_file": str(row.output_file),
            "recording_length": n_samples,
            "reference_budget": reference_budget,
            "reference_fraction": float(reference_fraction),
            "context_left_actual": actual_left,
            "context_right_actual": actual_right,
            "context_total_actual": actual_total,
            "context_available_fraction": available_fraction,
            "X": X,
            "y": y,
        })

    if len(recording_lengths) != 1:
        raise ValueError(
            "This experiment requires the same overall recording length for all "
            f"subjects so that the reference feature dimension is fixed. Found lengths: "
            f"{sorted(recording_lengths)}"
        )
    if not records:
        raise RuntimeError("No missing-window records were loaded")
    return records

def load_split_manifest(split_csv, available_subjects, n_splits=5):
    """Read externally generated assignments; this model script never splits subjects."""
    split_path = Path(split_csv).expanduser().resolve()
    if not split_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {split_path}")
    split_df = pd.read_csv(split_path)
    required = {"stage", "outer_fold", "fold", "subject", "role"}
    missing = required - set(split_df.columns)
    if missing:
        raise ValueError(f"Split manifest missing columns: {sorted(missing)}")
    split_df["subject"] = pd.to_numeric(split_df["subject"], errors="raise").astype(int)
    available = set(int(s) for s in available_subjects)
    manifest_subjects = set(split_df.loc[split_df["stage"] == "subject_partition", "subject"])
    unknown = sorted(available - manifest_subjects)
    if unknown:
        raise ValueError(f"Subjects missing from split manifest: {unknown[:10]}")
    # Some subjects may not have a recording for every missing percentage.
    # Retain the shared manifest assignment and intersect it with available subjects.
    partition = split_df[split_df["stage"] == "subject_partition"]
    dev_all = set(partition.loc[partition["role"] == "development_pool", "subject"])
    test_all = set(partition.loc[partition["role"] == "independent_test", "subject"])
    if not dev_all or not test_all or dev_all & test_all or dev_all | test_all != manifest_subjects:
        raise ValueError("Invalid development/test partition in split manifest.")
    dev = dev_all & available
    independent_test = test_all & available
    if not dev or not independent_test:
        raise ValueError("This percentage must have records from both development and independent-test subjects.")

    folds = []
    outer = split_df[split_df["stage"] == "outer_cv"]
    for fold_idx in range(1, n_splits + 1):
        part = outer[outer["outer_fold"] == fold_idx]
        train_all = set(part.loc[part["role"] == "train", "subject"])
        valid_all = set(part.loc[part["role"] == "validation", "subject"])
        train = train_all & available
        valid = valid_all & available
        if not train or not valid or train & valid or train | valid != dev:
            raise ValueError(
                f"Percentage-specific subject assignments are invalid in outer fold {fold_idx}. "
                "Check that this percentage has enough subjects in every fold."
            )
        folds.append((fold_idx, train, valid))
    # Each development subject must be a validation subject exactly once.
    validation_subjects = [s for _, _, valid in folds for s in valid]
    if len(validation_subjects) != len(dev) or set(validation_subjects) != dev:
        raise ValueError("Each development subject must be validation-held-out exactly once.")
    return dev, independent_test, folds, split_df

def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    if len(y_true) > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        pcc = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        pcc = float("nan")
    return {
        "RMSE": rmse,
        "MAE": mae,
        "PCC": pcc,
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "NRMSE_std": float(rmse / (np.std(y_true) + 1e-12)),
    }


def evaluate_records(records, predictions, fold_idx, prediction_path):
    """Predict held-out windows and stream sample predictions to CSV."""
    record_metric_rows = []
    prediction_path = Path(prediction_path)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = True

    for record, pred in zip(records, predictions, strict=True):
        truth = record["y"]
        metrics = calculate_metrics(truth, pred)
        record_metric_rows.append({
            "fold": fold_idx,
            "subject": record["subject"],
            "center": record["center"],
            "percentage": record["percentage"],
            "start_sample": record["start"],
            "stop_sample_exclusive": record["stop"],
            "output_file": record["output_file"],
            "n_samples": len(truth),
            "recording_length": record.get("recording_length"),
            "reference_budget_samples": record.get("reference_budget"),
            "reference_fraction": record.get("reference_fraction"),
            "context_left_actual": record.get("context_left_actual"),
            "context_right_actual": record.get("context_right_actual"),
            "context_total_actual": record.get("context_total_actual"),
            "context_available_fraction": record.get("context_available_fraction"),
            **metrics,
        })

        # Write one missing-window record at a time
        sample_df = pd.DataFrame({
            "fold": np.full(len(truth), fold_idx, dtype=np.int16),
            "subject": np.full(len(truth), record["subject"], dtype=np.int32),
            "center": record["center"],
            "percentage": np.full(len(truth), record["percentage"], dtype=np.int16),
            "sample_index": np.arange(record["start"], record["stop"], dtype=np.int32),
            "ground_truth": truth,
            "prediction": pred,
        })
        sample_df.to_csv(
            prediction_path, mode="w" if write_header else "a",
            header=write_header, index=False,
        )
        write_header = False

    return pd.DataFrame(record_metric_rows)


METRICS = ["RMSE","MAE","PCC","R2","NRMSE_std"]


def summarize_segment_metrics(record_df, metric_columns, group_columns=None):
    """Summarize metrics that were calculated independently for each missing segment."""
    if record_df.empty:
        return pd.DataFrame()
    group_columns = group_columns or []
    if group_columns:
        grouped = record_df.groupby(group_columns, dropna=False)
    else:
        grouped = [(None, record_df)]
    rows = []
    for key, group in grouped:
        row = {}
        if group_columns:
            if len(group_columns) == 1 and not isinstance(key, tuple):
                key = (key,)
            row.update(dict(zip(group_columns, key)))
        row["n_segments"] = int(len(group))
        for metric in metric_columns:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else float("nan")
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def build_summary_metrics_table(validation_summary, validation_by_pct,
                                test_summary, test_by_pct, metric_columns,
                                percentages):
    """Summarize per-segment metrics for CV and independent test, overall/by ratio."""
    rows = []
    test_pct = {int(r["percentage"]): r for r in test_by_pct.to_dict(orient="records")}
    valid_pct = {int(r["percentage"]): r for r in validation_by_pct.to_dict(orient="records")}

    def add_row(scope, percentage, valid_row, test_row):
        row = {"scope": scope, "percentage": percentage,
               "validation_n_segments": valid_row.get("n_segments", 0),
               "test_n_segments": test_row.get("n_segments", 0)}
        for metric in metric_columns:
            row[f"validation_{metric}_mean"] = valid_row.get(f"{metric}_mean", np.nan)
            row[f"validation_{metric}_std"] = valid_row.get(f"{metric}_std", np.nan)
            row[f"test_{metric}_mean"] = test_row.get(f"{metric}_mean", np.nan)
            row[f"test_{metric}_std"] = test_row.get(f"{metric}_std", np.nan)
        rows.append(row)

    add_row("overall", "all", validation_summary, test_summary)
    for pct in percentages:
        add_row("by_percentage", int(pct),
                valid_pct.get(int(pct), {}), test_pct.get(int(pct), {}))
    return pd.DataFrame(rows)


class Solver:
    """Batched ADMM for the exact linear epsilon-SVR dual with free intercept.
    Use z=a/C as the numerical dual variable. For each output, minimize
    .5*(C/sigma)*||X.T z||^2 - (y/sigma).T z + alpha*||z||_1,
    with sum(z)=0 and |z|<=1. This reparameterization preserves the
    original raw-unit primal objective and the original C and epsilon.
    Split the quadratic/equality and L1/box terms. Reuse one thin SVD
    across every output and grid point. Certify in original units.
    """
    def __init__(self,X):
        self.mu = X.mean(0)
        self.X = X-self.mu
        self.U,s,_=torch.linalg.svd(self.X,full_matrices=False)
        self.d=s.square()[:,None]

    def fit(self,Y,c,alpha,args,warm=None):
        X,n = self.X,len(Y)
        sigma = Y.std(0,unbiased=False)
        # Constant targets have the exact solution w=0, b=constant.
        constant = Y.amax(0)==Y.amin(0)
        sigma = torch.where(constant,torch.ones_like(sigma),sigma)
        C,eps = c/(n*sigma),alpha*sigma
        y = Y-Y.mean(0)
        v = torch.zeros_like(y) if warm is None else warm
        u = torch.zeros_like(v)
        rho = torch.ones_like(C)
        lin = y/sigma
        eig = self.d*(C/sigma)
        upper = torch.full_like(C,float('inf'))
        lower = torch.zeros_like(C)
        W = X.new_zeros((X.shape[1],Y.shape[1]))
        b = torch.zeros_like(C)
        active=torch.arange(Y.shape[1],device=X.device)
        result_w,result_b,result_v=W.clone(),b.clone(),v.clone()
        worst=0.
        for it in range(1,args.max_iter+1):
            rhs = v-u+lin/rho
            rhs = rhs-rhs.mean(0)
            z = rhs-self.U@((eig/(rho+eig))*(self.U.T@rhs))
            z = z-z.mean(0)
            old = v
            relaxed = 1.6*z-0.6*old
            d = relaxed+u
            v = d.sign()*(d.abs()-alpha/rho).clamp(0.,1.)
            u = u+relaxed-v
            if it!=1 and it%20 and it!=args.max_iter:
                continue
            pr = (z-v).norm(dim=0)
            dr = rho*(v-old).norm(dim=0)
            factor = torch.where(pr>5*dr,2.,torch.where(dr>5*pr,0.5,1.)).to(rho)
            if it<=200:
                old_rho=rho
                rho = (rho*factor).clamp(0.01,100.)
                u = u*old_rho/rho
            # Balance positive and negative masses for a dual-feasible bound.
            pos,neg = v.relu(),(-v).relu()
            p,q = pos.sum(0),neg.sum(0)
            mass = torch.minimum(p,q)
            a = C*(pos*(mass/p.clamp_min(1e-300))-neg*(mass/q.clamp_min(1e-300)))
            dual = (y*a).sum(0)-eps*a.abs().sum(0)-0.5*(X.T@a).square().sum(0)
            w = X.T@(C*z)
            r = Y-X@w
            # Exact optimal intercept at fixed w: midpoint of middle endpoints.
            ends = torch.cat((r-eps,r+eps)).sort(dim=0).values
            bias = (ends[n-1]+ends[n])*0.5
            reg = 0.5*w.square().sum(0)
            primal = reg+C*((r-bias).abs()-eps).relu().sum(0)
            take = primal<upper
            W = torch.where(take,w,W)
            b = torch.where(take,bias-self.mu@w,b)
            upper = torch.minimum(upper,primal)
            lower = torch.maximum(lower,dual)
            gap = (upper-lower)/upper.clamp_min(1e-12)
            if not bool(torch.isfinite(gap).all()) or float(gap.min()) < -1e-7:
                raise ArithmeticError("Invalid primal/dual bounds")
            done=gap<=args.gap_tol
            if bool(done.any()):
                dest=active[done]
                result_w[:,dest]=W[:,done]
                result_b[dest]=b[done]
                result_v[:,dest]=v[:,done]
                worst=max(worst,float(gap[done].max()))
                keep=~done
                if not bool(keep.any()):
                    return result_w,result_b,result_v,it,worst
                active,C,eps,rho,upper,lower,b=[q[keep] for q in (active,C,eps,rho,upper,lower,b)]
                Y,y,lin,eig,v,u,W=[q[:,keep] for q in (Y,y,lin,eig,v,u,W)]
        raise RuntimeError(f"SVR gap {float(gap.max()):.3g} exceeds tolerance at c={c}, alpha={alpha}. "
                           "Increase --max-iter and resume. No unconverged score was used.")


def save(path,**arrays):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,**arrays)
    os.replace(tmp,path)


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=lambda x:x.item())+'\n')


def fit_blocks(X,Y,V,grid,folder,args,final=False):
    """Cache validation predictions to avoid refitting a different CV solution."""
    folder.mkdir(exist_ok=True,parents=True)
    m=Y.shape[1]
    blocks=list(range(0,m,args.batch_outputs))
    paths=[]
    sec=0.
    finished=0
    solver=None
    for bi,start in enumerate(blocks):
        end=min(start+args.batch_outputs,m)
        path=folder/f'output_{start:05d}.npz'
        paths.append(path)
        if path.exists():
            continue
        if solver is None:
            solver=Solver(X)
        tic=time.perf_counter()
        warm=None
        pred,steps,gaps=[],[],[]
        partial=path.with_suffix(".partial.npz")
        previous=0.
        if partial.exists() and not final:
            with np.load(partial) as d:
                warm=torch.as_tensor(d['warm'],device=X.device)
                pred=list(d['pred'])
                steps=list(d['steps'])
                gaps=list(d['gaps'])
                previous=float(d['elapsed'])
            print(f'Resuming {folder.name} at grid {len(pred)+1}',flush=True)
        for j,(c,alpha) in enumerate(grid):
            if j<len(pred):
                continue
            W,b,warm,it,gap=solver.fit(Y[:,start:end],c,alpha,args,warm)
            pred.append((V@W+b).cpu().numpy())
            steps.append(it)
            gaps.append(gap)
            if not final and (j+1)%6==0 and j+1<len(grid):
                save(partial,warm=warm.cpu().numpy(),pred=pred,steps=steps,gaps=gaps,
                     elapsed=previous+time.perf_counter()-tic)
            if bi==0 or args.verbose:
                print(f'  {folder.name} grid {j+1}/{len(grid)} c={c:g} alpha={alpha:g} '
                      f'iterations={it} gap={gap:.2g} elapsed={time.perf_counter()-tic:.1f}s',flush=True)
        extra=dict(W=W.cpu().numpy(),b=b.cpu().numpy()) if final else {}
        save(path,pred=pred,steps=steps,gaps=gaps,**extra)
        partial.unlink(missing_ok=True)
        elapsed=previous+time.perf_counter()-tic
        sec+=elapsed
        finished+=end-start
        print(f'{folder.name} outputs {end}/{m}, block {elapsed:.1f}s, '
              f'rough remaining in this fold {(m-end)*sec/finished/3600:.2f} h',flush=True)
        if not final and bi==0:
            total=sum(math.ceil(round(4096*p/100)/args.batch_outputs) for p in [5,10,15,25,50,75])
            if X.shape[1]==1024 and len(grid)==36:
                print(f'First-block extrapolation for all six CV searches: '
                      f'{5*total*elapsed/3600:.2f} GPU/CPU hours at this speed '
                      '(excludes I/O and final fits, assumes equal cost per block).',flush=True)
    return paths


def collect(paths,key,index=None):
    parts=[]
    for path in paths:
        with np.load(path) as d:
            parts.append(d[key] if index is None else d[key][index])
    return np.concatenate(parts,axis=-1)


def run(args,pct,records):
    tic=time.perf_counter()
    out=Path(args.output_dir)/f'percentage_{pct:03d}'
    out.mkdir(parents=True,exist_ok=True)
    cache=out/'_cache'
    ids=np.array([r['subject'] for r in records])
    dev,test,folds,_=load_split_manifest(args.split_csv,ids)
    if len({len(r['y']) for r in records})!=1:
        raise ValueError("All gaps in one percentage must have the same length")
    x=np.stack([r['X'] for r in records]).astype('float64')
    y=np.stack([r['y'] for r in records]).astype('float64')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite context or target")
    grid=[(c,a) for a in args.alpha_grid for c in args.c_grid]
    print(f'{pct}% X={x.shape} Y={y.shape}, development subjects={len(dev)}, '
          f'test subjects={len(test)}, grid={len(grid)}',flush=True)
    config=dict(percentage=pct,data_dir=str(args.data_dir),metadata=str(args.metadata_csv),
                split=str(args.split_csv),reference_fraction=args.reference_fraction,
                batch_outputs=args.batch_outputs,gap_tol=args.gap_tol,grid=grid,
                X_shape=x.shape,Y_shape=y.shape,device=str(args.device))
    digest=hashlib.sha256(json.dumps(config,sort_keys=True).encode())
    for obj in (x,y,ids,Path(args.split_csv).read_bytes(),Path(args.metadata_csv).read_bytes(),
                Path(__file__).read_bytes()):
        digest.update(obj)
    key=digest.hexdigest()
    marker=out/'run.sha256'
    if marker.exists() and marker.read_text()!=key:
        raise ValueError(f'Different inputs or settings in {out}. Use a new --output-dir.')
    marker.write_text(key)
    dump(out/'settings.json',config)
    X=torch.as_tensor(x,device=args.device)
    Y=torch.as_tensor(y,device=args.device)
    def idx(subjects):
        return np.flatnonzero(np.isin(ids,list(subjects)))
    def subset(ii):
        return [records[i] for i in ii]
    rows,held=[],[]
    total=np.zeros(len(grid))
    count=0
    for k,tr,va in folds:
        t,v=idx(tr),idx(va)
        print(f'Fold {k}: train={len(t)}, validation={len(v)} segments',flush=True)
        paths=fit_blocks(X[t],Y[t],X[v],grid,cache/f'fold_{k}',args)
        held.append((k,v,paths))
        # Accumulate squared errors over output blocks BEFORE taking segment RMSE.
        sse=np.zeros((len(grid),len(v)))
        gaps=np.zeros(len(grid))
        steps=np.zeros(len(grid),int)
        offset=0
        for path in paths:
            with np.load(path) as d:
                pred=d['pred']
                end=offset+pred.shape[-1]
                sse+=np.square(pred-y[v,offset:end]).sum(axis=2)
                gaps=np.maximum(gaps,d['gaps'])
                steps=np.maximum(steps,d['steps'])
                offset=end
        assert offset==y.shape[1]
        rmse=np.sqrt(sse/offset)
        if not np.isfinite(rmse).all():
            raise ArithmeticError('Nonfinite validation RMSE')
        total+=rmse.sum(axis=1)
        count+=len(v)
        for j,(c,a) in enumerate(grid):
            rows.append(dict(fold=k,c=c,alpha=a,n_segments=len(v),mean_RMSE=rmse[j].mean(),
                             max_relative_gap=gaps[j],max_iterations=steps[j]))
        pd.DataFrame(rows).to_csv(out/'cv_search_folds.csv',index=False)
        if k==1:
            print(f'Fold 1 finished after {(time.perf_counter()-tic)/3600:.3f} h in this invocation',flush=True)
    losses=total/count
    best=int(losses.argmin())
    c,a=grid[best]
    pd.DataFrame([dict(c=u,alpha=v,n_segments=count,mean_RMSE=losses[j],selected=j==best)
                  for j,(u,v) in enumerate(grid)]).to_csv(out/'cv_search_grid.csv',index=False)
    print(f'Selected c={c:g}, alpha={a:g}, pooled validation RMSE={losses[best]:.8g}',flush=True)
    val=[]
    for k,v,paths in held:
        folder=out/f'fold_{k}'
        df=evaluate_records(subset(v),collect(paths,'pred',best),k,folder/'validation_predictions.csv')
        df.to_csv(folder/'validation_metrics_per_record.csv',index=False)
        val.append(df)
    val=pd.concat(val,ignore_index=True)
    assert np.isclose(val.RMSE.mean(),losses[best],rtol=1e-9,atol=1e-18)
    val.to_csv(out/'validation_metrics_per_record.csv',index=False)
    for cols,name in [(['fold'],'fold_metrics'),(['fold','percentage'],'fold_metrics_by_percentage')]:
        summarize_segment_metrics(val,METRICS,cols).to_csv(out/(name+'.csv'),index=False)
    t,v=idx(dev),idx(test)
    paths=fit_blocks(X[t],Y[t],X[v],[(c,a)],cache/'final',args,True)
    folder=out/'independent_test'
    pred=collect(paths,'pred',0)
    W,b=collect(paths,'W'),collect(paths,'b')
    save(out/'final_model.npz',W=W,b=b,c=c,alpha=a,sigma=y[t].std(0),
         reference_fraction=args.reference_fraction,percentage=pct)
    df=evaluate_records(subset(v),pred,0,folder/'predictions.csv')
    df.to_csv(folder/'metrics_per_record.csv',index=False)
    vs,ts=[summarize_segment_metrics(z,METRICS).iloc[0].to_dict() for z in (val,df)]
    vp,tp=[summarize_segment_metrics(z,METRICS,['percentage']) for z in (val,df)]
    tp.to_csv(folder/'metrics_by_percentage.csv',index=False)
    validation=dict(overall=vs,by_percentage=vp.to_dict('records'))
    testing=dict(overall=ts,by_percentage=tp.to_dict('records'))
    dump(out/'validation_metrics_summary.json',validation)
    dump(folder/'metrics.json',testing)
    build_summary_metrics_table(vs,vp,ts,tp,METRICS,[pct]).to_csv(out/'summary_metrics.csv',index=False)
    dump(out/'summary.json',dict(settings=config,selected_c=c,selected_alpha=a,
         validation_metrics=validation,independent_test_metrics=testing,
         seconds_this_invocation=time.perf_counter()-tic))
    print(f'Completed {out}, test RMSE={ts["RMSE_mean"]:.8g}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',default=DEFAULT_DATA_DIR)
    p.add_argument('--metadata-csv')
    p.add_argument('--split-csv')
    p.add_argument('--output-dir',default=DEFAULT_OUT)
    p.add_argument('--percentage',type=int,nargs='+',help='One or more integer percentages, default all six')
    p.add_argument('--reference-fraction',type=float,default=.25)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--batch-outputs',type=int,default=128,help='Number of output positions solved together')
    p.add_argument('--c-grid',type=float,nargs='+',default=[.01,.1,1,10,100,1000])
    p.add_argument('--alpha-grid',type=float,nargs='+',default=[0,.01,.05,.1,.2,.5])
    p.add_argument('--gap-tol',type=float,default=1e-5)
    p.add_argument('--max-iter',type=int,default=30000)
    p.add_argument('--verbose',action='store_true')
    args=p.parse_args()
    args.data_dir=Path(args.data_dir).expanduser().resolve()
    args.metadata_csv=args.metadata_csv or args.data_dir/'missing_segments.csv'
    args.split_csv=args.split_csv or args.data_dir/'subject_split.csv'
    if (args.batch_outputs<1 or args.max_iter<1 or not 0<args.gap_tol<1 or
        any(not math.isfinite(x) or x<=0 for x in args.c_grid) or
        any(not math.isfinite(x) or x<0 for x in args.alpha_grid)):
        p.error('Invalid batch size, iteration count, tolerance or grid')
    meta=load_metadata(args.data_dir,args.metadata_csv)
    available=set(meta.percentage.unique())
    groups=args.percentage or sorted(available)
    if (not args.percentage and len(available)!=6) or not set(groups)<=available:
        p.error(f'Check requested percentages. Available: {sorted(available)}')
    args.device=resolve_device(args.device)
    for pct in groups:
        print(f'Loading {pct}% ...',flush=True)
        records=build_records(args.data_dir,meta[meta.percentage==pct],args.reference_fraction)
        run(args,int(pct),records)
        del records


if __name__=='__main__':
    main()
