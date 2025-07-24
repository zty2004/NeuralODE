# NeuralODE

We apply Neural Network, specifically MLP to solve ODE, and compare this method with traditional numerical method. 

## MLP method

We use conda to control package version.

```sh
conda create -n neural_ode python=3.8
conda activate neural_ode
pip install -r requirements.txt
python3 experiment/mlp/visualize.py
```

## RK4 method

```sh
python3 experiment/rk4/rk4.py
```

## Team

- Sun Zhengjia
- Tang Jingfan
- Zuo Tianyou