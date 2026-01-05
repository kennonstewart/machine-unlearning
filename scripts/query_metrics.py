"""Helper functions for querying and loading .npz metric files."""

from __future__ import annotations
from typing import Dict, Any, Optional
from pathlib import Path
import numpy as np


def load_metrics_file(filepath: Path) -> Dict[str, Any]:
    """
    Load a single .npz file and return as dictionary.
    
    Args:
        filepath: Path to .npz file
        
    Returns:
        Dictionary containing all arrays and metadata from the file
    """
    with np.load(filepath) as data:
        return {key: data[key] for key in data.keys()}


def load_multiple_metrics(filepaths: list[Path]) -> list[Dict[str, Any]]:
    """
    Load multiple .npz files and return list of dictionaries.
    
    Args:
        filepaths: List of paths to .npz files
        
    Returns:
        List of dictionaries, one per file
    """
    return [load_metrics_file(fp) for fp in filepaths]


def get_metadata(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract metadata fields from loaded data.
    
    Args:
        data: Dictionary from load_metrics_file()
        
    Returns:
        Dictionary containing only metadata fields
    """
    metadata_keys = [
        "algorithm", "drift", "tau", "deletion_size",
        "delta", "eta", "eta0", "schedule", "R",
        "intervention_type", "intervention_alpha", "intervention_beta", "n_seeds"
    ]
    return {key: data.get(key) for key in metadata_keys if key in data}


def list_available_metrics(data: Dict[str, Any]) -> list[str]:
    """
    Get list of metric keys in a file.
    
    Args:
        data: Dictionary from load_metrics_file()
        
    Returns:
        Sorted list of all keys in the data
    """
    return sorted(data.keys())


def get_time_series(data: Dict[str, Any], metric_name: str, statistic: str = "mean") -> np.ndarray:
    """
    Extract time series metric from loaded data.
    
    Args:
        data: Dictionary from load_metrics_file()
        metric_name: Base metric name (e.g., "regret_unlearn")
        statistic: Statistic to extract ("mean", "std", "median", "p5", "p25", "p75", "p95")
        
    Returns:
        NumPy array with the time series
        
    Raises:
        KeyError: If the requested metric is not found
    """
    key = f"{metric_name}_{statistic}"
    if key not in data:
        raise KeyError(f"Metric '{key}' not found in data. Available metrics: {list(data.keys())[:10]}...")
    return data[key]


def get_scalar_metric(data: Dict[str, Any], metric_name: str, statistic: str = "mean") -> float:
    """
    Extract scalar metric from loaded data.
    
    Args:
        data: Dictionary from load_metrics_file()
        metric_name: Base metric name (e.g., "recovery_time")
        statistic: Statistic to extract ("mean", "std", "median", "p5", "p25", "p75", "p95")
        
    Returns:
        Scalar value
        
    Raises:
        KeyError: If the requested metric is not found
    """
    key = f"{metric_name}_{statistic}"
    if key not in data:
        raise KeyError(f"Metric '{key}' not found in data. Available metrics: {list(data.keys())[:10]}...")
    value = data[key]
    # Convert numpy scalar to Python float
    if isinstance(value, np.generic):
        return float(value)
    return value


def list_all_metrics(metrics_dir: Path) -> None:
    """
    List all available .npz files with their parameters.
    
    Args:
        metrics_dir: Directory containing .npz files
    """
    files = sorted(metrics_dir.glob("*.npz"))
    print(f"Found {len(files)} metrics files in {metrics_dir}\n")
    
    if len(files) == 0:
        print("No .npz files found.")
        return
    
    # Show first 20 files as examples
    print("Sample files (first 20):")
    for f in files[:20]:
        print(f"  {f.name}")
    
    if len(files) > 20:
        print(f"\n... and {len(files) - 20} more files")
    
    # Count by algorithm and stream type
    algo_counts = {}
    for f in files:
        name = f.stem.replace("_metrics", "")
        parts = name.split("_")
        if len(parts) >= 2:
            algo = parts[0]
            stream = parts[1] if len(parts) > 1 else "unknown"
            key = f"{algo}_{stream}"
            algo_counts[key] = algo_counts.get(key, 0) + 1
    
    print(f"\nBreakdown by algorithm and stream type:")
    for key, count in sorted(algo_counts.items()):
        print(f"  {key}: {count} files")


def parse_intervention_from_filename(filename: str) -> Dict[str, Any]:
    """
    Parse intervention information from filename.
    
    Args:
        filename: Filename (with or without extension)
        
    Returns:
        Dictionary with intervention_type, intervention_alpha, intervention_beta
    """
    name = Path(filename).stem.replace("_metrics", "")
    
    # Check for intervention in filename
    if "intervpartial_reset" in name:
        interv_type = "partial_reset"
        # Extract alpha value
        alpha = None
        if "alpha" in name:
            parts = name.split("alpha")
            if len(parts) > 1:
                alpha_str = parts[1].split("_")[0]
                try:
                    alpha = float(alpha_str)
                except ValueError:
                    pass
        return {"intervention_type": interv_type, "intervention_alpha": alpha, "intervention_beta": None}
    elif "intervdecay" in name:
        interv_type = "decay"
        # Extract beta value
        beta = None
        if "beta" in name:
            parts = name.split("beta")
            if len(parts) > 1:
                beta_str = parts[1].split("_")[0]
                try:
                    beta = float(beta_str)
                except ValueError:
                    pass
        return {"intervention_type": interv_type, "intervention_alpha": None, "intervention_beta": beta}
    else:
        # No intervention (baseline)
        return {"intervention_type": None, "intervention_alpha": None, "intervention_beta": None}


def query_metrics(
    metrics_dir: Path,
    algorithm: Optional[str] = None,
    stream_type: Optional[str] = None,
    tau: Optional[int] = None,
    deletion_size: Optional[int] = None,
    delta: Optional[float] = None,
    schedule: Optional[str] = None,
    intervention_type: Optional[str] = None,
    intervention_alpha: Optional[float] = None,
    intervention_beta: Optional[float] = None,
) -> list[Path]:
    """
    Find .npz files matching the specified parameter filters.
    
    Note: Intervention information is parsed from filenames since it's not stored in metadata.
    
    Args:
        metrics_dir: Directory containing .npz files
        algorithm: Filter by algorithm ("OGD" or "ONS")
        stream_type: Filter by stream type ("stationary" or "drift")
        tau: Filter by deletion time
        deletion_size: Filter by deletion size
        delta: Filter by delta parameter (ONS only)
        schedule: Filter by schedule parameter (OGD only)
        intervention_type: Filter by intervention type ("partial_reset", "decay", or None for baseline)
        intervention_alpha: Filter by intervention alpha parameter
        intervention_beta: Filter by intervention beta parameter
        
    Returns:
        List of file paths matching all specified criteria
    """
    files = list(metrics_dir.glob("*.npz"))
    matches = []
    
    for f in files:
        # Parse filename to get basic parameters (algorithm, stream_type)
        name = f.stem.replace("_metrics", "")
        parts = name.split("_")
        
        if len(parts) < 2:
            continue
        
        file_algo = parts[0]
        file_stream = parts[1] if len(parts) > 1 else None
        
        # Quick filter on filename before loading
        if algorithm and file_algo != algorithm:
            continue
        if stream_type and file_stream != stream_type:
            continue
        
        # Parse intervention from filename
        file_interv = parse_intervention_from_filename(f.name)
        
        # Check intervention filters (from filename)
        if intervention_type is not None:
            if intervention_type == 'baseline':
                if file_interv['intervention_type'] is not None:
                    continue
            else:
                if file_interv['intervention_type'] != intervention_type:
                    continue
        if intervention_alpha is not None:
            file_alpha = file_interv.get('intervention_alpha')
            if file_alpha is None or abs(file_alpha - intervention_alpha) > 1e-6:
                continue
        if intervention_beta is not None:
            file_beta = file_interv.get('intervention_beta')
            if file_beta is None or abs(file_beta - intervention_beta) > 1e-6:
                continue
        
        # Load file to check metadata for other parameters
        try:
            data = load_metrics_file(f)
            
            # Check all specified filters
            if algorithm and data.get('algorithm') != algorithm:
                continue
            if stream_type:
                is_drift = data.get('drift', False)
                if stream_type == 'drift' and not is_drift:
                    continue
                if stream_type == 'stationary' and is_drift:
                    continue
            if tau is not None and data.get('tau') != tau:
                continue
            if deletion_size is not None and data.get('deletion_size') != deletion_size:
                continue
            if delta is not None:
                file_delta = data.get('delta')
                if file_delta is None or abs(file_delta - delta) > 1e-6:
                    continue
            if schedule and data.get('schedule') != schedule:
                continue
            
            matches.append(f)
            
        except Exception as e:
            # Skip files that can't be loaded
            print(f"Warning: Could not load {f.name}: {e}")
            continue
    
    return matches


if __name__ == "__main__":
    # Example usage
    from pathlib import Path
    
    metrics_dir = Path("results/deletion_sweeps/metrics/aggregated")
    
    if metrics_dir.exists():
        print("=== Listing all metrics ===")
        list_all_metrics(metrics_dir)
        
        print("\n=== Query example: OGD drift, tau=200, del=10 ===")
        matches = query_metrics(
            metrics_dir,
            algorithm="OGD",
            stream_type="drift",
            tau=200,
            deletion_size=10
        )
        print(f"Found {len(matches)} matching files:")
        for match in matches[:10]:
            print(f"  {match.name}")
        if len(matches) > 10:
            print(f"  ... and {len(matches) - 10} more")
    else:
        print(f"Metrics directory {metrics_dir} not found.")

