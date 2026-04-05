"""
Agentic Feedback Vortex (AFV) — core library.
"""
from src.afv_model   import AFVSystem, compute_N_star, afv_intensity, make_homogeneous_system
from src.graph_utils import compute_spectral_radius, make_kregular_alpha
from src.mitigations import SignalDampening, CircuitBreakerRouting, HierarchicalGating, build_all_mitigations
from src.metrics     import task_completion_rate, mean_convergence_time, token_echo_gain

__version__ = "1.0.0"
__author__  = "Aditya Diwan"
__email__   = "diwanaditya964@gmail.com"
