# LPBF

| [English](README.md) | Português |

Um simples simluador de difusão de calor em LPBF feito para aprender FEM.

## Rodando

Requisitos:

- CUDA
- Python

Rodando:

```bash
git clone https://github.com/gammag4/lpbf_fem.git
cd lpbf_fem
conda create -n lpbf  # Ou pip -m venv venv
conda activate lpbf   # Ou source venv/bin/activate
pip install -r requirements.txt
python main.py
```

Controles:

- WASD/Mouse: Mover câmera
- IJKL: Mover laser
- Up/Down arrows: Mostrar/esconder layers de materiais
