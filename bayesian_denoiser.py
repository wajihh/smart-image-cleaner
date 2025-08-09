import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam

def bayesian_denoising(y_obs, freqs, noise_sigma=0.1, steps=2000, lr=0.01):
    pyro.clear_param_store()

    y_tensor = torch.tensor(y_obs, dtype=torch.float32)
    freqs_tensor = torch.tensor(freqs, dtype=torch.float32)

    def model():
        x_prior = pyro.sample("x", dist.Normal(0., 1.0 / freqs_tensor.sqrt()).to_event(1))
        pyro.sample("obs", dist.Normal(x_prior, noise_sigma).to_event(1), obs=y_tensor)

    def guide():
        mu = pyro.param("mu", torch.randn_like(y_tensor))
        sigma = pyro.param("sigma", torch.ones_like(y_tensor), constraint=dist.constraints.positive)
        pyro.sample("x", dist.Normal(mu, sigma).to_event(1))


    svi = SVI(model, guide, Adam({"lr": lr}), loss=Trace_ELBO())
    for step in range(steps):
        svi.step()
    
    mu = pyro.param("mu").detach().numpy()
    return mu










