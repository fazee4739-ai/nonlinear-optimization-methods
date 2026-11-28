# Literature sources for the individual assignment

This is a verified source list and reading guide, not a drafted literature
review. It contains 12 papers relevant to the five methods and the current
Rosenbrock/Himmelblau experiments. Matching BibTeX entries are in
`references.bib`. Publisher pages may require institutional access; open
author or archive copies are linked where available.

| Key | Paper | Why it belongs in this report |
|---|---|---|
| `armijo1966minimization` | [Armijo (1966), *Minimization of Functions Having Lipschitz Continuous First Partial Derivatives*](https://msp.org/pjm/1966/16-1/pjm-v16-n1-p01-s.pdf) | Original sufficient-decrease/backtracking source for the manual GD implementation. Explain why a variable step can be accepted without exact line search. |
| `fletcher1964conjugate` | [Fletcher & Reeves (1964), *Function Minimization by Conjugate Gradients*](https://academic.oup.com/comjnl/article-abstract/7/2/149/335311) | Early nonlinear CG method and historical starting point. It is **not** the exact CG update used by SciPy. |
| `polak1969convergence` | [Polak & Ribiere (1969), *Note sur la convergence de méthodes de directions conjuguées*](https://www.numdam.org/item/M2AN_1969__3_1_35_0/) | Source for the Polak--Ribiere nonlinear CG variant. SciPy 1.15.2's implementation uses the nonnegative PR+ update; verify this distinction when describing the code. |
| `hager2006survey` | [Hager & Zhang (2006), *A Survey of Nonlinear Conjugate Gradient Methods*](https://people.clas.ufl.edu/hager/files/cg_survey.pdf) | Summarizes nonlinear CG variants, their line searches, memory needs, and convergence conditions. Useful for comparing Fletcher--Reeves with Polak--Ribiere. |
| `fletcher1970variable` | [Fletcher (1970), *A New Approach to Variable Metric Algorithms*](https://academic.oup.com/comjnl/article-abstract/13/3/317/345520) | One of the original quasi-Newton papers associated with BFGS. Discuss inverse-Hessian approximation rather than computing exact second derivatives. |
| `shanno1970conditioning` | [Shanno (1970), *Conditioning of Quasi-Newton Methods for Function Minimization*](https://www.ams.org/journals/mcom/1970-24-111/S0025-5718-1970-0274029-X/S0025-5718-1970-0274029-X.pdf) | Original BFGS-era analysis of quasi-Newton update conditioning; helps explain the method's curvature information and cost. |
| `nelder1965simplex` | [Nelder & Mead (1965), *A Simplex Method for Function Minimization*](https://academic.oup.com/comjnl/article-abstract/7/4/308/354237) | Original derivative-free simplex method. Supports the function-only baseline and its higher function-evaluation count. |
| `lagarias1998neldermead` | [Lagarias et al. (1998), *Convergence Properties of the Nelder--Mead Simplex Method in Low Dimensions*](https://epubs.siam.org/doi/10.1137/S1052623496303470) | Gives limited theoretical results in one and two dimensions and discusses counterexamples. Do not claim its strict-convexity results guarantee convergence on these nonconvex benchmarks. |
| `kingma2015adam` | [Kingma & Ba (2015), *Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980) | Original adaptive first/second-moment algorithm. The current code uses full deterministic gradients, unlike the stochastic setting emphasized in the paper. |
| `reddi2018adam` | [Reddi et al. (2018), *On the Convergence of Adam and Beyond*](https://research.google/pubs/on-the-convergence-of-adam-and-beyond/) | Shows a counterexample to unrestricted Adam convergence and motivates variants such as AMSGrad. Use to qualify any claim based only on observed successful runs. |
| `defossez2022adam` | [Défossez et al. (2022), *A Simple Convergence Proof of Adam and AdaGrad*](https://mlanthology.org/tmlr/2022/defossez2022tmlr-simple/) | More recent convergence analysis for smooth, possibly nonconvex objectives under stated assumptions and parameter choices. Its theorem does not automatically apply to this fixed-parameter experiment. |
| `more1981testing` | [Moré, Garbow & Hillstrom (1981), *Testing Unconstrained Optimization Software*](https://doi.org/10.1145/355934.355936) | Methodological foundation for benchmark functions, robustness, and fair optimization software comparisons. Supports reporting iterations and evaluations alongside time. |

## Suggested structure for a short literature review

1. **Problem and comparison design:** introduce smooth unconstrained nonlinear
   optimization and explain why both convergence and evaluation cost matter
   (`more1981testing`).
2. **Gradient methods:** GD with Armijo backtracking (`armijo1966minimization`),
   then nonlinear CG from Fletcher--Reeves to Polak--Ribiere and later survey
   (`fletcher1964conjugate`, `polak1969convergence`, `hager2006survey`).
3. **Curvature and derivative-free methods:** BFGS quasi-Newton updates
   (`fletcher1970variable`, `shanno1970conditioning`); Nelder--Mead and its
   qualified low-dimensional theory (`nelder1965simplex`,
   `lagarias1998neldermead`).
4. **Adaptive-gradient development:** Adam's moments and bias correction,
   followed by the convergence caveat and later qualified theory
   (`kingma2015adam`, `reddi2018adam`, `defossez2022adam`).

## Accuracy notes for the report

- The local SciPy 1.15.2 `CG` source computes
  `beta_k = max(0, dot(y_k, g_{k+1}) / dot(g_k, g_k))`: Polak--Ribiere+.
  Cite [SciPy's `minimize` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html)
  for the implementation detail; this documentation is **not** counted among
  the 12 papers.
- Rosenbrock and Himmelblau are nonconvex. Observed success from the selected
  starts is not a global convergence proof, and specific assumptions in the
  cited theorems must be checked before applying them.
- Adam's original motivation is noisy or stochastic gradients. Our use of
  exact full gradients is an experimental comparison, not a replication of
  the original training setting.
- Cite each paper for a specific claim in the report. Avoid presenting a list
  of 12 summaries without comparing what the methods assume and provide.
