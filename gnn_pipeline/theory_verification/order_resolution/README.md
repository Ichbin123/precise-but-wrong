# Resolution--Aliasing Verification

This directory verifies the finite-operator theorem and separates local-constant superconcentration from the behavior of higher-order local polynomials.

For Gaussian exposure and Gaussian kernel, with `rho=h/sd(G)` and `theta=rho^2/(1+rho^2)`, the highest-degree coefficient of the population order-`p` fit to a degree-`q` monomial has gain

```text
gamma_p(q;rho) = sum_{k=0}^{min(p,q)} C(q,k) theta^k (1-theta)^(q-k)
               = P{Bin(q,theta) <= p}.
```

Scope:

- if `q<=p`, polynomial reproduction is exact for every bandwidth whenever the moment matrix is nonsingular;
- for `q<=2`, the gain is the complete endpoint-contrast attenuation;
- for `q>=3`, lower-order terms can alias into the endpoint contrast, so the gain describes only the highest-degree component;
- as bandwidth grows, the local polynomial approaches the global `L2(P_G)` polynomial projection;
- the `O(h^-2)` collapse of endpoint-contrast weights is specific to local constant, while local-linear weights approach global OLS contrast weights.

`verify_resolution_aliasing.py` performs six checks:

1. the Gaussian highest-degree coefficient matches the binomial-tail expression for `q<=8`;
2. complete contrast attenuation is exact for `q<=2`;
3. large bandwidth converges to the global Gaussian polynomial projection;
4. the cubic/order-1 example tends to contrast 3 when the target contrast is 1;
5. LC contrast weights are `O(h^-2)` with `O(h^-4)` remainder;
6. LL contrast weights converge to global OLS contrast weights rather than superconcentrating.

Run:

```bash
python verify_resolution_aliasing.py
python run_aliasing_experiment.py
python make_resolution_aliasing_figure.py
```

The cubic experiment uses 300 replications at six relative bandwidths and writes `aliasing_cubic_raw.csv`, `aliasing_cubic_summary.csv`, and `fig_resolution_aliasing.png`.
