# Deployment

This directory contains production deployment artifacts for the Network Anomaly Detection System.

## Files

| File | Description |
|---|---|
| `inference_wrapper.py` | Thread-safe Python API wrapper for SIEM/REST integration |

## Integration Examples

### Direct Python API

```python
from deployment.inference_wrapper import NISDInferenceEngine

# Initialize engine (loads model once, caches for reuse)
engine = NISDInferenceEngine(model_type='random_forest')

# Single sample prediction
result = engine.predict_single({
    'duration': 0, 'protocol_type': 'tcp', 'service': 'http',
    'flag': 'SF', 'src_bytes': 215, 'dst_bytes': 45076,
    # ... all 41 NSL-KDD features
})
print(result)
# {'predicted_class': 'Normal', 'confidence': 0.9821, 'alert_level': 'INFO', ...}

# Batch prediction from DataFrame
import pandas as pd
df = pd.read_csv('data/sample_input.csv')
results = engine.predict_batch(df)
```

### Docker (see main README for full commands)

```bash
docker build -t nads:latest .
docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/models:/app/models \
    nads:latest src/inference.py --input data/sample_input.csv
```

### SIEM Integration Notes

- **Splunk**: Use the Python wrapper in a Splunk custom search command or modular input
- **Elastic SIEM**: Call via Watcher action or ingest pipeline processor
- **IBM QRadar**: Wrap in a QRadar App Framework custom action
- **Alert levels**: CRITICAL/HIGH/MEDIUM/LOW/INFO map directly to SIEM severity tiers
