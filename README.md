# Reproducible Hydroclimatic Pipeline · Huanta (`repro-lab-2`)

**EN:** Hybrid Residual GRU Neural Network for monthly precipitation forecasting (`PRECTOTCORR`) in Huanta, Peru. Built with fixed seeds, temporal split without data leakage, and multi-seed evaluation.
**ES:** Red Neuronal Híbrida Residual GRU para pronóstico de precipitación mensual (`PRECTOTCORR`) en Huanta, Perú. Construido con semillas fijas, partición temporal sin fuga de datos y evaluación multi-semilla.

## How to reproduce / Cómo reproducir
```bash
git clone <this-repo-url> && cd repro-lab-2
pip install -r requirements.txt
PYTHONHASHSEED=0 python src/train.py --seed 42
```

## Expected output (seed 42) / Resultado esperado (semilla 42)
```json
{"seed": 42, "data_md5": "8dd9c1057904eebadb3d060ad9e89c87", "mae_mm": 19.3034, "rmse_mm": 28.952, "r2": 0.6734, "nse": 0.6734}
```

Full 5-seed results (`mean ± SD`) / Resultados completos con 5 semillas: `results_summary.csv`

## Environment / Entorno
* Python `3.13.18`
* Packages pinned in `requirements.txt`
* Dataset (`data/Dataset_Huanta_1.csv`) MD5: `8dd9c1057904eebadb3d060ad9e89c87`
