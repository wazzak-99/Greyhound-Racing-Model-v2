import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
from scipy.stats import norm
from scipy.special import ndtr, ndtri
from scipy.optimize import minimize

np.random.seed(67)

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def compute_win_probs(mu: np.ndarray, gh_params = tuple[np.ndarray, np.ndarray], sigma: float = 1.0) -> np.ndarray:
    """
    Compute win probabilities given `mu` as the recovered or generated latent means.
    """
    mu = np.asarray(mu, dtype=float)
    n = len(mu)
    gh_u, gh_w = gh_params

    # delta_matrix[i, j] = advantage of runner i over runner j
    delta_matrix = (mu[:, None] - mu[None, :]) / sigma

    # broadcast over quadrature points -> shape (n, n, n_points)
    args = gh_u[None, None, :] + delta_matrix[:, :, None]

    term = 1 - norm.cdf(args)
    idx = np.arange(n)
    term[idx, idx, :] = 1.0  # neutralize self-comparison (j == i)

    prod = np.prod(term, axis=1)   # product over rivals, shape (n, n_points)
    q = prod @ gh_w                # weighted sum over quadrature points, shape (n,)
    return q

def make_gh_nodes(n_points: int = 32):
    """
    Computes nodes and weights for Gauss-Hermite.
    """
    nodes, weights = np.polynomial.hermite.hermgauss(n_points)
    u = np.sqrt(2) * nodes
    w = weights / np.sqrt(np.pi)  
    return u, w

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------

@dataclass
class Runner:
    name:       str
    win_odds:   str

    raw_prob:       Optional[float] = field(default=None, repr=False)
    implied_prob:   Optional[float] = field(default=None, repr=False)
    mu_hat:         Optional[float] = field(default=None, repr=False)

    @property
    def raw_implied_prob(self) -> float:
        return 1.0 / self.win_odds

class Race:
    """
    ## Example:
    Initialise a Race instance like this:
    >>> MARKET_ODDS = [6.79, 9.08, 4.34, 10.04, 65.72, 6.19,  3.77] 
    >>> names = ['Dog A', 'Dog B', 'Dog C', 'Dog D', 'Dog E', 'Dog F', 'Dog G']
    >>> runners = [Runner(name=n, win_odds=o) for n, o in zip(names, MARKET_ODDS)]
    >>> race = Race(runners)

    Then, run these methods:
    >>> race.strip_overround() 
    >>> race.recover_mus()
    >>> race.summary()   
    """
    def __init__(self, runners: list[Runner], sigma: float = 1.0, gh_points: int = 32):
        self.runners    = runners
        self.sigma      = sigma
        self.n          = len(runners)
        self._is_fitted = False
        self.gh_params  = make_gh_nodes(gh_points)

    def _loss(self, free_mu: np.ndarray, target_q: np.ndarray) -> float:
        """
        Defines the objective for Nelder-Mead: sum of squared differences between
        GH-predicted win probs and observed market win probs.
        """
        mu = np.concatenate([[0.0], free_mu])
        return np.sum((compute_win_probs(mu, self.gh_params, self.sigma) - target_q) ** 2)

    def strip_overround(self) -> float:
        raw         = np.array([r.raw_implied_prob for r in self.runners])
        overround   = raw.sum()
        normalised  = raw / overround

        for r, rp, ip in zip(self.runners, raw, normalised):
            r.raw_prob      = rp
            r.implied_prob  = ip
        return float(overround)
    
    def recover_mus(self, verbose: bool = True) -> bool:
        """
        Recovers latent means by inverting the win probability integral.

        Sets runner.mu_hat for every runner.
        """
        if not all(r.implied_prob is not None for r in self.runners):
            self.strip_overround()

        target_q = np.array([r.implied_prob for r in self.runners])

        # use inverse cdf for initial guess, prevents 'flat' regions
        x0 = ndtri(1 - target_q[1:]) - ndtri(1 - target_q[0])
        x0 = np.clip(x0, -10, 10)

        result = minimize(
            self._loss,
            x0=x0,
            args=(target_q,),
            method='Nelder-Mead',
            options={'maxiter': 20000, 'xatol': 1e-7, 'fatol': 1e-14},
        )

        mu_hat = np.concatenate([[0.0], result.x])
        for r, mu in zip(self.runners, mu_hat):
            r.mu_hat = mu
        self._is_fitted = True

        if verbose:
            status = 'Converged' if result.success else 'Did NOT converge'
            print(f'{status} | loss={result.fun:.2e} | evals={result.nfev}')
            if result.fun > 1e-10:
                print(f'WARNING: Recovered latent means may not be accurate!')
        
        if result.success and result.fun > 1e-10:
            return True
        else:
            return False

    def price_h2h_normal(self, a: Runner, b: Runner) -> tuple[float, float]:
        """
        Price H2H between runners a and b using the normal model.
        """
        if not self._is_fitted:
            raise RuntimeError('Call recover_mus() before pricing H2H.')
        p_a = ndtr((b.mu_hat - a.mu_hat) / (self.sigma * np.sqrt(2)))
        return float(p_a), float(1.0 - p_a)

    def price_h2h_harville(self, a: Runner, b: Runner) -> tuple[float, float]:
        """
        Price H2H between runners a and b using Harville (naive).
        """
        if a.implied_prob is None:
            raise RuntimeError('Call strip_overround() first.')
        p_a = a.implied_prob / (a.implied_prob + b.implied_prob)
        return float(p_a), float(1.0 - p_a)
    
    def runners_df(self) -> pd.DataFrame:
        """
        Return runner pipeline attributes as a DataFrame.
        One row per runner.
        """
        return pd.DataFrame({
            'runner':       [r.name         for r in self.runners],
            'win_odds':     [r.win_odds     for r in self.runners],
            'raw_prob':     [r.raw_prob     for r in self.runners],
            'q_implied':    [r.implied_prob for r in self.runners],
            'mu_hat':       [r.mu_hat       for r in self.runners],
        }).set_index('runner')

    def h2h_df(self) -> pd.DataFrame:
        """
        Return H2H prices for all pairs as a DataFrame.
        One row per pair.
        """
        if not self._is_fitted:
            raise RuntimeError('Call recover_mus() before pricing H2H.')

        rows = []
        for i in range(self.n):
            for j in range(self.n):
                a, b          = self.runners[i], self.runners[j]
                p_normal,   _ = self.price_h2h_normal(a, b)
                p_harville, _ = self.price_h2h_harville(a, b)
                rows.append({
                    'runner_a':        a.name,
                    'runner_b':        b.name,
                    'p_a_normal':      p_normal,
                    'p_a_harville':    p_harville,
                    'odds_a_normal':   1 / p_normal,
                    'odds_a_harville': 1 / p_harville,
                })

        return pd.DataFrame(rows).set_index(['runner_a', 'runner_b'])

    def summary(self) -> None:
        """Print a formatted table of all runners and their pipeline attributes."""
        print(f"{'Runner':<12} {'Odds':>8} {'raw_prob':>10} {'q_implied':>11} {'mu_hat':>10}")
        print('=' * 55)
        for r in self.runners:
            rp = f'{r.raw_prob:.4f}'     if r.raw_prob     is not None else '—'
            ip = f'{r.implied_prob:.4f}' if r.implied_prob is not None else '—'
            mu = f'{r.mu_hat:.4f}'       if r.mu_hat       is not None else '—'
            print(f'{r.name:<12} {r.win_odds:>8.2f} {rp:>10} {ip:>11} {mu:>10}')

        pair_labels = []
        print(f"\n{'Pair':<14} {'Normal':>10} {'Harville':>10}")
        print('=' * 66)

        for i in range(self.n):
            for j in range(i + 1, self.n):
                a, b          = self.runners[i], self.runners[j]
                p_normal,   _ = self.price_h2h_normal(a, b)
                p_harville, _ = self.price_h2h_harville(a, b)
                pair_labels.append(f"{a.name[4:]}v{b.name[4:]}")
                print(f'{a.name+" vs "+b.name:<14} {p_normal:>10.4f}'
                    f' {p_harville:>10.4f}')

        print('=' * 66)

