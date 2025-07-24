# NeuralODE

We apply Neural Network, specifically MLP to solve ODE, and compare this method with traditional numerical method. 

## Install

### Clone

```shell
git clone ssh://git@focs.ji.sjtu.edu.cn:2222/tang_jingfan/NeuralODE.git
```

### Create virtual environment

```shell
conda create -n neural_ode python=3.8
conda activate neural_ode
pip install -r requirements.txt
```

### Run

```shell
chmod +x drive
./drive --help //get help message
```

## Result

### Outputs

You can see the results in dir `outputs`.

We choose 4 traditional methods

- Runge-Kutta 4
- Adaptive RK
- Adams-Bashforth
- Adams-Moulton

comparing to NN (Neural Network).

## Team

- Sun Zhengjia
- Tang Jingfan
- Zuo Tianyou