# LPBF

| English | [Português](README_PT.md) |

A simple heat diffusion simulation on LPBF built to learn FEM.

## Running

Requirements:

- CUDA
- Python

Running:

```bash
git clone https://github.com/gammag4/lpbf_fem.git
cd lpbf_fem
conda create -n lpbf  # Or pip -m venv venv
conda activate lpbf   # Or source venv/bin/activate
pip install -r requirements.txt
python main.py 6 4 6 # grid_size_x grid_size_y grid_size_z
```

Controls:

- WASD/Mouse: Move camera
- IJKL: Move laser
- Up/Down arrows: Display/hide material layers
