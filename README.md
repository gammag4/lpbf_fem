# LPBF

A simple heat diffusion simulation on LPBF built to learn FEM.

## Running

Requirements:

- CUDA
- Python

```bash
git clone https://github.com/gammag4/lpbf_fem.git
cd lpbf_fem
conda create -n lpbf  # Or pip -m venv venv
conda activate lpbf   # Or source venv/bin/activate
pip install -r requirements.txt
python main.py
```

Controls:

- WASD/Mouse: Move camera
- IJKL: Move laser
- Up/Down arrows: Display/hide material layers
