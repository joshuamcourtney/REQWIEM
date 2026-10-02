"""
Batched Data Recording and Animation System for N-Dimensional cuQuantum Simulations

This module provides high-performance, asynchronous data recording that doesn't impact
the cuQuantum runtime, along with GPU-accelerated post-processing and animation.

Key Features:
- Asynchronous batched I/O with thread-safe buffering
- Support for arbitrary N-dimensional systems (3D, 4D, 5D, etc.)
- Full wavefunction recording with compression options
- Position and momentum projections onto all 2D dimensional planes
- Berry phase calculation from wavepacket trajectories
- GPU-accelerated FFT for momentum space transformations
- Memory-aware batch sizing based on available GPU memory

Author: Generated for cuQuantum-based quantum dynamics simulations
"""

import numpy as np
import cupy as cp
import threading
import queue
import json
import os
import time
import gc
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Callable, Any, Union
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import itertools
import warnings

# Animation and visualization imports
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable

# =============================================================================
# MEMORY MANAGEMENT UTILITIES
# =============================================================================

def get_gpu_memory_info() -> Tuple[int, int]:
    """Get available and total GPU memory in bytes."""
    mempool = cp.get_default_memory_pool()
    free_bytes = cp.cuda.runtime.memGetInfo()[0]
    total_bytes = cp.cuda.runtime.memGetInfo()[1]
    return free_bytes, total_bytes


def estimate_statevector_memory(n_qubits: int, dtype: np.dtype = np.complex128) -> int:
    """Estimate memory for a statevector in bytes."""
    n_states = 2 ** n_qubits
    return n_states * np.dtype(dtype).itemsize


def calculate_optimal_batch_size(
    n_qubits: int,
    n_spatial_dims: int,
    target_memory_fraction: float = 0.3,
    min_batch: int = 10,
    max_batch: int = 500
) -> int:
    """
    Calculate optimal batch size based on available GPU memory.
    
    Args:
        n_qubits: Total number of qubits in the system
        n_spatial_dims: Number of spatial dimensions
        target_memory_fraction: Fraction of free GPU memory to use for buffering
        min_batch: Minimum batch size
        max_batch: Maximum batch size
        
    Returns:
        Optimal batch size for recording
    """
    free_bytes, _ = get_gpu_memory_info()
    
    # Memory per wavefunction record
    n_states = 2 ** n_qubits
    wf_memory = n_states * 16  # complex128 = 16 bytes
    
    # Target memory allocation
    target_bytes = int(free_bytes * target_memory_fraction)
    
    # Calculate batch size
    optimal_batch = max(min_batch, min(max_batch, target_bytes // wf_memory))
    
    return optimal_batch


# =============================================================================
# N-DIMENSIONAL SYSTEM PARAMETERS
# =============================================================================

@dataclass
class NDSystemParameters:
    """
    Parameters for an N-dimensional quantum system.
    
    Supports arbitrary number of spatial dimensions with per-dimension configuration.
    """
    # Dimension configuration: list of qubits per dimension
    qubits_per_dim: List[int] = field(default_factory=lambda: [8, 8, 8])
    
    # Physical parameters per dimension
    masses: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    frequencies: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    box_sizes: List[float] = field(default_factory=lambda: [10.0, 10.0, 10.0])
    
    # Initial position (per dimension)
    initial_positions: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    
    # Initial momenta (per dimension)
    initial_momenta: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    
    # Time parameters
    timestep: float = 10.0
    start_time: float = 0.0
    stop_time: float = 1000.0
    
    # Physical constants (atomic units)
    hbar: float = 1.0
    
    # Coupling parameters
    diabatic_offset: float = 0.0  # vert parameter
    coupling_strength: float = 0.0  # lambda parameter
    
    def __post_init__(self):
        """Compute derived quantities."""
        self.n_dims = len(self.qubits_per_dim)
        
        # Grid dimensions per axis
        self.grid_sizes = [2**q for q in self.qubits_per_dim]
        
        # Grid spacings
        self.grid_spacings = [L / N for L, N in zip(self.box_sizes, self.grid_sizes)]
        
        # Momentum grid spacings
        self.momentum_spacings = [2 * np.pi / L for L in self.box_sizes]
        
        # Nyquist momenta
        self.nyquist_momenta = [np.pi / dx for dx in self.grid_spacings]
        
        # Total spatial states
        self.n_spatial_states = np.prod(self.grid_sizes)
        
        # Qubit counts
        self.n_spatial_qubits = sum(self.qubits_per_dim)
        self.n_total_qubits = self.n_spatial_qubits + 1  # +1 for ancilla
        self.n_total_states = 2 ** self.n_total_qubits
        
        # Qubit register ranges
        self.qubit_ranges = []
        start = 0
        for n_q in self.qubits_per_dim:
            self.qubit_ranges.append(list(range(start, start + n_q)))
            start += n_q
        self.ancilla_qubit = self.n_spatial_qubits
        
        # Dimension labels
        self.dim_labels = self._generate_dim_labels()
    
    def _generate_dim_labels(self) -> List[str]:
        """Generate dimension labels (x, y, z, w, v, ...)."""
        base_labels = ['x', 'y', 'z', 'w', 'v', 'u', 't', 's']
        if self.n_dims <= len(base_labels):
            return base_labels[:self.n_dims]
        else:
            return [f'd{i}' for i in range(self.n_dims)]
    
    def get_coordinate_grids(self) -> List[np.ndarray]:
        """Get 1D coordinate arrays for each dimension."""
        grids = []
        for i in range(self.n_dims):
            N = self.grid_sizes[i]
            L = self.box_sizes[i]
            grids.append((np.arange(N) - N/2) * self.grid_spacings[i])
        return grids
    
    def get_momentum_grids(self) -> List[np.ndarray]:
        """Get 1D momentum arrays for each dimension (FFT-shifted)."""
        grids = []
        for i in range(self.n_dims):
            N = self.grid_sizes[i]
            dk = self.momentum_spacings[i]
            k = np.fft.fftfreq(N, d=self.grid_spacings[i]) * 2 * np.pi
            grids.append(np.fft.fftshift(k))
        return grids


# =============================================================================
# BATCHED DATA RECORDER - N-DIMENSIONAL
# =============================================================================

class BatchedNDRecorder:
    """
    High-performance batched data recorder for N-dimensional quantum simulations.
    
    Features:
    - Asynchronous I/O that doesn't block GPU computation
    - Thread-safe buffering with automatic flushing
    - Efficient binary storage for large wavefunctions
    - Automatic batch size optimization based on GPU memory
    """
    
    def __init__(
        self,
        output_dir: str,
        params: NDSystemParameters,
        batch_size: Optional[int] = None,
        max_threads: int = 4,
        compression: bool = True
    ):
        """
        Initialize the batched recorder.
        
        Args:
            output_dir: Directory for output files
            params: N-dimensional system parameters
            batch_size: Batch size (auto-calculated if None)
            max_threads: Maximum number of I/O threads
            compression: Whether to use compression for wavefunction storage
        """
        self.output_dir = output_dir
        self.params = params
        self.max_threads = max_threads
        self.compression = compression
        
        # Calculate optimal batch size if not provided
        if batch_size is None:
            self.batch_size = calculate_optimal_batch_size(
                params.n_total_qubits,
                params.n_dims
            )
        else:
            self.batch_size = batch_size
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Thread synchronization
        self.lock = threading.Lock()
        self.semaphore = threading.Semaphore(max_threads)
        self.write_threads: List[threading.Thread] = []
        
        # Data buffers
        self.wavefunction_buffer: List[Tuple[float, np.ndarray]] = []
        self.observable_buffer: List[Tuple[float, Dict[str, Any]]] = []
        self.ancilla_buffer: List[Tuple[float, np.ndarray]] = []
        
        # File handles for streaming
        self._init_output_files()
        
        # Record count for progress tracking
        self.record_count = 0
        
        print(f"BatchedNDRecorder initialized:")
        print(f"  Dimensions: {params.n_dims}")
        print(f"  Grid sizes: {params.grid_sizes}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Output directory: {output_dir}")
    
    def _init_output_files(self):
        """Initialize output files and save metadata."""
        # Save system parameters
        metadata = {
            'n_dims': self.params.n_dims,
            'qubits_per_dim': self.params.qubits_per_dim,
            'grid_sizes': self.params.grid_sizes,
            'box_sizes': self.params.box_sizes,
            'grid_spacings': self.params.grid_spacings,
            'n_spatial_states': int(self.params.n_spatial_states),
            'n_total_states': int(self.params.n_total_states),
            'timestep': self.params.timestep,
            'dim_labels': self.params.dim_labels,
            'compression': self.compression
        }
        
        with open(os.path.join(self.output_dir, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Initialize observable file with header
        obs_file = os.path.join(self.output_dir, 'observables.txt')
        header_parts = ['time']
        for label in self.params.dim_labels:
            header_parts.extend([f'<{label}>', f'sigma_{label}'])
        header_parts.extend(['P_ancilla_0', 'P_ancilla_1', 'norm'])
        
        with open(obs_file, 'w') as f:
            f.write('\t'.join(header_parts) + '\n')
    
    def add_wavefunction_record(self, time: float, statevector: np.ndarray):
        """
        Add a wavefunction record to the buffer.
        
        Args:
            time: Current simulation time
            statevector: Full statevector (complex128)
        """
        with self.lock:
            self.wavefunction_buffer.append((time, np.copy(statevector)))
            self.record_count += 1
            
            if len(self.wavefunction_buffer) >= self.batch_size:
                self._flush_wavefunction_buffer_async()
    
    def add_observable_record(
        self,
        time: float,
        position_expectations: List[float],
        position_stds: List[float],
        ancilla_populations: np.ndarray,
        norm: float
    ):
        """
        Add an observable record to the buffer.
        
        Args:
            time: Current simulation time
            position_expectations: <x_i> for each dimension
            position_stds: sigma_i for each dimension
            ancilla_populations: [P0, P1] populations
            norm: Total norm of statevector
        """
        record = {
            'position_exp': position_expectations,
            'position_std': position_stds,
            'ancilla_pop': ancilla_populations,
            'norm': norm
        }
        
        with self.lock:
            self.observable_buffer.append((time, record))
            
            if len(self.observable_buffer) >= self.batch_size:
                self._flush_observable_buffer_async()
    
    def _flush_wavefunction_buffer_async(self):
        """Asynchronously flush wavefunction buffer to disk."""
        if not self.wavefunction_buffer:
            return
        
        # Take ownership of buffer data
        data = self.wavefunction_buffer.copy()
        self.wavefunction_buffer.clear()
        
        # Start async write
        thread = threading.Thread(
            target=self._write_wavefunction_batch,
            args=(data,)
        )
        thread.start()
        self.write_threads.append(thread)
    
    def _write_wavefunction_batch(self, data: List[Tuple[float, np.ndarray]]):
        """Write a batch of wavefunctions to disk."""
        try:
            self.semaphore.acquire()
            
            # Sort by time to ensure correct ordering
            sorted_data = sorted(data, key=lambda x: x[0])
            
            # Determine filename based on batch
            batch_id = int(sorted_data[0][0] * 100)  # Use time as batch ID
            
            if self.compression:
                filename = os.path.join(
                    self.output_dir, 
                    f'wavefunction_batch_{batch_id:08d}.npz'
                )
                times = np.array([t for t, _ in sorted_data])
                wavefunctions = np.array([wf for _, wf in sorted_data])
                np.savez_compressed(filename, times=times, wavefunctions=wavefunctions)
            else:
                filename = os.path.join(
                    self.output_dir,
                    f'wavefunction_batch_{batch_id:08d}.npy'
                )
                times = np.array([t for t, _ in sorted_data])
                wavefunctions = np.array([wf for _, wf in sorted_data])
                np.save(filename, {'times': times, 'wavefunctions': wavefunctions})
                
        finally:
            self.semaphore.release()
    
    def _flush_observable_buffer_async(self):
        """Asynchronously flush observable buffer to disk."""
        if not self.observable_buffer:
            return
        
        data = self.observable_buffer.copy()
        self.observable_buffer.clear()
        
        thread = threading.Thread(
            target=self._write_observable_batch,
            args=(data,)
        )
        thread.start()
        self.write_threads.append(thread)
    
    def _write_observable_batch(self, data: List[Tuple[float, Dict]]):
        """Write a batch of observables to disk."""
        try:
            self.semaphore.acquire()
            
            sorted_data = sorted(data, key=lambda x: x[0])
            
            lines = []
            for time, record in sorted_data:
                parts = [f'{time:.6f}']
                for exp, std in zip(record['position_exp'], record['position_std']):
                    parts.extend([f'{exp:.12e}', f'{std:.12e}'])
                parts.extend([
                    f'{record["ancilla_pop"][0]:.12e}',
                    f'{record["ancilla_pop"][1]:.12e}',
                    f'{record["norm"]:.12e}'
                ])
                lines.append('\t'.join(parts) + '\n')
            
            obs_file = os.path.join(self.output_dir, 'observables.txt')
            with open(obs_file, 'a') as f:
                f.writelines(lines)
                
        finally:
            self.semaphore.release()
    
    def flush_all(self):
        """Flush all buffers and wait for completion."""
        with self.lock:
            self._flush_wavefunction_buffer_async()
            self._flush_observable_buffer_async()
        
        self.wait_for_writes()
    
    def wait_for_writes(self):
        """Wait for all pending write operations to complete."""
        for thread in self.write_threads:
            if thread.is_alive():
                thread.join()
        self.write_threads.clear()
    
    def cleanup_finished_threads(self):
        """Remove finished threads from the tracking list."""
        self.write_threads = [t for t in self.write_threads if t.is_alive()]
    
    def get_statistics(self) -> Dict:
        """Get recording statistics."""
        return {
            'total_records': self.record_count,
            'pending_wavefunction': len(self.wavefunction_buffer),
            'pending_observable': len(self.observable_buffer),
            'active_threads': len([t for t in self.write_threads if t.is_alive()])
        }


# =============================================================================
# WAVEFUNCTION ANALYSIS UTILITIES
# =============================================================================

def extract_position_distribution_nd(
    statevector: np.ndarray,
    params: NDSystemParameters,
    use_gpu: bool = True
) -> np.ndarray:
    """
    Extract N-dimensional position probability distribution.
    
    Args:
        statevector: Full statevector
        params: System parameters
        use_gpu: Whether to use GPU acceleration
        
    Returns:
        N-dimensional probability distribution array
    """
    if use_gpu:
        sv = cp.asarray(statevector)
        probs = cp.abs(sv) ** 2
        
        # Sum over ancilla states
        n_spatial = params.n_spatial_states
        position_probs = probs[:n_spatial] + probs[n_spatial:2*n_spatial]
        
        # Reshape to N-dimensional grid (Fortran order for qubit convention)
        shape = tuple(params.grid_sizes)
        position_probs_nd = cp.asnumpy(position_probs).reshape(shape, order='F')
    else:
        probs = np.abs(statevector) ** 2
        n_spatial = params.n_spatial_states
        position_probs = probs[:n_spatial] + probs[n_spatial:2*n_spatial]
        shape = tuple(params.grid_sizes)
        position_probs_nd = position_probs.reshape(shape, order='F')
    
    return position_probs_nd


# === PASTE THIS INTO batched_cuquantum_recorder.py ===
# Replace the extract_momentum_distribution_nd function (around line 500)

def extract_momentum_distribution_nd(
    statevector: np.ndarray,
    params: 'NDSystemParameters',
    use_gpu: bool = True
) -> np.ndarray:
    """
    Extract N-dimensional momentum probability distribution via FFT.
    
    Args:
        statevector: Full statevector
        params: System parameters
        use_gpu: Whether to use GPU acceleration (falls back to CPU if unavailable)
        
    Returns:
        N-dimensional momentum distribution array
    """
    n_spatial = params.n_spatial_states
    shape = tuple(params.grid_sizes)
    
    # Try GPU first, fall back to CPU if cuFFT unavailable
    if use_gpu:
        try:
            sv = cp.asarray(statevector)
            
            # Separate diabatic states
            psi_0 = sv[:n_spatial].reshape(shape, order='F')
            psi_1 = sv[n_spatial:2*n_spatial].reshape(shape, order='F')
            
            # FFT to momentum space
            psi_k_0 = cp.fft.fftn(psi_0)
            psi_k_1 = cp.fft.fftn(psi_1)
            
            # Sum probabilities and shift
            momentum_probs = cp.abs(psi_k_0)**2 + cp.abs(psi_k_1)**2
            momentum_probs = cp.fft.fftshift(momentum_probs)
            
            return cp.asnumpy(momentum_probs)
        
        except (ImportError, Exception) as e:
            # cuFFT not available, fall back to NumPy
            print(f"GPU FFT unavailable ({type(e).__name__}), using CPU fallback")
            use_gpu = False
    
    # CPU fallback using NumPy
    psi_0 = statevector[:n_spatial].reshape(shape, order='F')
    psi_1 = statevector[n_spatial:2*n_spatial].reshape(shape, order='F')
    
    psi_k_0 = np.fft.fftn(psi_0)
    psi_k_1 = np.fft.fftn(psi_1)
    
    momentum_probs = np.abs(psi_k_0)**2 + np.abs(psi_k_1)**2
    return np.fft.fftshift(momentum_probs)


def extract_ancilla_populations(
    statevector: np.ndarray,
    params: NDSystemParameters
) -> np.ndarray:
    """
    Extract ancilla (diabatic state) populations.
    
    Returns:
        Array [P_0, P_1] of ancilla populations
    """
    probs = np.abs(statevector) ** 2
    n_spatial = params.n_spatial_states
    
    P_0 = np.sum(probs[:n_spatial])
    P_1 = np.sum(probs[n_spatial:2*n_spatial])
    
    return np.array([P_0, P_1])


def compute_expectation_values_nd(
    statevector: np.ndarray,
    params: NDSystemParameters,
    use_gpu: bool = True
) -> Tuple[List[float], List[float]]:
    """
    Compute position expectation values and standard deviations for all dimensions.
    
    Returns:
        (expectations, std_devs): Lists of expectation values and standard deviations
    """
    position_probs = extract_position_distribution_nd(statevector, params, use_gpu)
    coord_grids = params.get_coordinate_grids()
    
    # Build meshgrid for all dimensions
    mesh = np.meshgrid(*coord_grids, indexing='ij')
    
    # Volume element
    dV = np.prod(params.grid_spacings)
    
    expectations = []
    std_devs = []
    
    for i, (X, label) in enumerate(zip(mesh, params.dim_labels)):
        # Expectation value
        x_exp = np.sum(position_probs * X)
        x2_exp = np.sum(position_probs * X**2) * dV
        
        # Standard deviation
        sigma = np.sqrt(max(0, x2_exp - x_exp**2))
        
        expectations.append(x_exp)
        std_devs.append(sigma)
    
    return expectations, std_devs


def project_to_2d_plane(
    nd_distribution: np.ndarray,
    params: NDSystemParameters,
    dim1: int,
    dim2: int,
    method: str = 'sum'
) -> np.ndarray:
    """
    Project an N-dimensional distribution onto a 2D plane.
    
    Args:
        nd_distribution: N-dimensional array
        params: System parameters
        dim1, dim2: Dimension indices for the projection plane
        method: 'sum' (integrate over other dims) or 'max' (maximum projection)
        
    Returns:
        2D projected distribution
    """
    n_dims = params.n_dims
    
    # Determine axes to reduce
    axes_to_reduce = [i for i in range(n_dims) if i not in (dim1, dim2)]
    
    if method == 'sum':
        # Integrate (sum) over other dimensions
        result = nd_distribution
        for axis in sorted(axes_to_reduce, reverse=True):
            result = np.sum(result, axis=axis)
    elif method == 'max':
        # Maximum intensity projection
        result = nd_distribution
        for axis in sorted(axes_to_reduce, reverse=True):
            result = np.max(result, axis=axis)
    else:
        raise ValueError(f"Unknown projection method: {method}")
    
    # Ensure correct axis ordering (dim1 is first, dim2 is second)
    if dim1 > dim2:
        result = result.T
    
    return result


def get_all_2d_projections(
    nd_distribution: np.ndarray,
    params: NDSystemParameters,
    method: str = 'sum'
) -> Dict[Tuple[int, int], np.ndarray]:
    """
    Get all unique 2D projections of an N-dimensional distribution.
    
    Args:
        nd_distribution: N-dimensional array
        params: System parameters
        method: Projection method ('sum' or 'max')
        
    Returns:
        Dictionary mapping (dim1, dim2) to 2D projection
    """
    projections = {}
    
    for dim1, dim2 in itertools.combinations(range(params.n_dims), 2):
        projections[(dim1, dim2)] = project_to_2d_plane(
            nd_distribution, params, dim1, dim2, method
        )
    
    return projections


# =============================================================================
# BERRY PHASE CALCULATION
# =============================================================================

class BerryPhaseCalculator:
    """
    Calculate geometric (Berry) phase from wavepacket dynamics.
    
    Supports both trajectory-based and overlap-based methods.
    """
    
    def __init__(self, params: NDSystemParameters):
        self.params = params
        self.trajectory: List[Tuple[float, np.ndarray]] = []  # (time, position)
        self.overlaps: List[Tuple[float, complex]] = []  # (time, overlap)
        self.previous_state: Optional[np.ndarray] = None
    
    def record_trajectory_point(
        self,
        time: float,
        statevector: np.ndarray
    ):
        """Record wavepacket centroid for trajectory-based Berry phase."""
        expectations, _ = compute_expectation_values_nd(statevector, self.params)
        position = np.array(expectations)
        self.trajectory.append((time, position))
    
    def record_overlap(
        self,
        time: float,
        statevector: np.ndarray
    ):
        """Record overlap with previous state for overlap-based Berry phase."""
        if self.previous_state is not None:
            # Normalize states
            norm_prev = np.linalg.norm(self.previous_state)
            norm_curr = np.linalg.norm(statevector)
            
            psi_prev = self.previous_state / norm_prev
            psi_curr = statevector / norm_curr
            
            overlap = np.vdot(psi_prev, psi_curr)
            self.overlaps.append((time, overlap))
        
        self.previous_state = np.copy(statevector)
    
    def calculate_trajectory_berry_phase(
        self,
        ci_position: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate Berry phase from wavepacket trajectory around a conical intersection.
        
        For 2D: γ = ∮ (x dy - y dx)/(x² + y²)
        
        Args:
            ci_position: Position of conical intersection (default: origin)
            
        Returns:
            (times, berry_phase): Arrays of times and accumulated Berry phase
        """
        if ci_position is None:
            ci_position = np.zeros(self.params.n_dims)
        
        times = np.array([t for t, _ in self.trajectory])
        positions = np.array([pos for _, pos in self.trajectory])
        
        # Relative positions from CI
        rel_pos = positions - ci_position
        
        berry_phase = np.zeros(len(times))
        
        for t in range(1, len(times)):
            # Position relative to CI
            x_prev = rel_pos[t-1]
            x_curr = rel_pos[t]
            
            # Displacement
            dx = x_curr - x_prev
            
            # Distance from CI
            r_squared = np.sum(x_prev**2)
            
            if r_squared > 1e-10:  # Avoid singularity
                # Geometric phase contribution (generalized to N-D)
                # For 2D: d_theta = (x dy - y dx) / r²
                # For N-D: we compute the solid angle subtended
                if self.params.n_dims == 2:
                    d_theta = (x_prev[0] * dx[1] - x_prev[1] * dx[0]) / r_squared
                else:
                    # For higher dimensions, use the first two coordinates as the "reaction plane"
                    d_theta = (x_prev[0] * dx[1] - x_prev[1] * dx[0]) / r_squared
                
                berry_phase[t] = berry_phase[t-1] + d_theta
            else:
                berry_phase[t] = berry_phase[t-1]
        
        return times, berry_phase

    def calculate_overlap_berry_phase(
        self,
        energies: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate Berry phase from state overlaps with dynamical phase removal.
        
        Args:
            energies: Array of energy expectation values (for dynamical phase removal)
            
        Returns:
            (times, berry_phase, total_phase, dynamical_phase)
        """
        if len(self.overlaps) == 0:
            raise ValueError("No overlap data recorded. Call record_overlap() during simulation.")
        
        times = np.array([t for t, _ in self.overlaps])
        overlaps = np.array([o for _, o in self.overlaps])
        
        n_points = len(times)
        
        # Total phase from overlaps
        total_phase = np.zeros(n_points)
        for i in range(1, n_points):
            phase_change = -np.angle(overlaps[i])
            total_phase[i] = total_phase[i-1] + phase_change
        
        # Dynamical phase
        dynamical_phase = np.zeros(n_points)
        if energies is not None:
            # Handle dimension mismatch: energies might have different length
            if len(energies) == n_points + 1:
                # energies includes t=0, overlaps don't
                energies = energies[1:]  # Skip first energy
            elif len(energies) != n_points:
                print(f"Warning: energies length ({len(energies)}) != times length ({n_points}), skipping dynamical phase")
                energies = None
            
            if energies is not None:
                for i in range(1, n_points):
                    dt = times[i] - times[i-1]
                    E_avg = 0.5 * (energies[i-1] + energies[i])
                    dynamical_phase[i] = dynamical_phase[i-1] - E_avg * dt
        
        # Berry phase = Total - Dynamical
        berry_phase = total_phase - dynamical_phase
        
        return times, berry_phase, total_phase, dynamical_phase


# =============================================================================
# N-DIMENSIONAL ANIMATION SYSTEM
# =============================================================================

class NDAnimator:
    """
    Create animations for N-dimensional quantum simulations.
    
    Features:
    - All 2D projection planes for position and momentum
    - Berry phase evolution
    - Ancilla population dynamics
    - GPU-accelerated projection computation
    """
    
    def __init__(
        self,
        params: NDSystemParameters,
        output_dir: str,
        use_gpu: bool = True
    ):
        self.params = params
        self.output_dir = output_dir
        self.use_gpu = use_gpu
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Precompute coordinate grids for plotting
        self.coord_grids = params.get_coordinate_grids()
        self.momentum_grids = params.get_momentum_grids()
        
        # Projection plane labels
        self.plane_pairs = list(itertools.combinations(range(params.n_dims), 2))
    
    def load_wavefunction_data(self, data_dir: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load wavefunction data from batched files."""
        import glob
        
        # Find all batch files
        pattern = os.path.join(data_dir, 'wavefunction_batch_*.npz')
        batch_files = sorted(glob.glob(pattern))
        
        if not batch_files:
            pattern = os.path.join(data_dir, 'wavefunction_batch_*.npy')
            batch_files = sorted(glob.glob(pattern))
        
        all_times = []
        all_wavefunctions = []
        
        for f in batch_files:
            if f.endswith('.npz'):
                data = np.load(f)
                all_times.extend(data['times'])
                all_wavefunctions.extend(data['wavefunctions'])
            else:
                data = np.load(f, allow_pickle=True).item()
                all_times.extend(data['times'])
                all_wavefunctions.extend(data['wavefunctions'])
        
        # Sort by time
        sort_idx = np.argsort(all_times)
        times = np.array(all_times)[sort_idx]
        wavefunctions = np.array(all_wavefunctions)[sort_idx]
        
        return times, wavefunctions
    
    def create_position_projection_animation(
        self,
        times: np.ndarray,
        wavefunctions: np.ndarray,
        dim1: int,
        dim2: int,
        timestep_sampling: int = 1,
        fps: int = 20,
        colormap: str = 'hot'
    ) -> str:
        """
        Create animation of position distribution projected onto a 2D plane.
        
        Args:
            times: Time array
            wavefunctions: Array of wavefunctions
            dim1, dim2: Dimensions for projection
            timestep_sampling: Sample every N timesteps
            fps: Frames per second
            colormap: Matplotlib colormap name
            
        Returns:
            Path to saved animation file
        """
        # Sample timesteps
        times = times[::timestep_sampling]
        wavefunctions = wavefunctions[::timestep_sampling]
        
        # Compute projections for all timesteps
        print(f"Computing {self.params.dim_labels[dim1]}-{self.params.dim_labels[dim2]} position projections...")
        
        projections = []
        for wf in wavefunctions:
            pos_dist = extract_position_distribution_nd(wf, self.params, self.use_gpu)
            proj = project_to_2d_plane(pos_dist, self.params, dim1, dim2)
            projections.append(proj)
        
        projections = np.array(projections)
        
        # Setup figure
        label1 = self.params.dim_labels[dim1]
        label2 = self.params.dim_labels[dim2]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Coordinate extents
        x1 = self.coord_grids[dim1]
        x2 = self.coord_grids[dim2]
        extent = [x1[0], x1[-1], x2[0], x2[-1]]
        
        # Log scale with epsilon
        epsilon = 1e-12
        log_proj = np.log10(projections[0] + epsilon)
        vmin = np.percentile(log_proj[log_proj > -11], 5)
        vmax = np.max(log_proj)
        
        im = ax.imshow(
            log_proj.T,
            extent=extent,
            origin='lower',
            cmap=colormap,
            vmin=vmin,
            vmax=vmax,
            aspect='equal',
            interpolation='gaussian'
        )
        
        ax.set_xlabel(f'{label1} (a.u.)', fontsize=12)
        ax.set_ylabel(f'{label2} (a.u.)', fontsize=12)
        title = ax.set_title(f't = {times[0]:.1f} a.u.', fontsize=14)
        
        cbar = plt.colorbar(im, ax=ax, label='log₁₀(Probability)')
        
        def update(frame):
            log_proj = np.log10(projections[frame] + epsilon)
            im.set_data(log_proj.T)
            title.set_text(f't = {times[frame]:.1f} a.u.')
            return [im, title]
        
        ani = animation.FuncAnimation(
            fig, update,
            frames=len(times),
            interval=1000//fps,
            blit=False
        )
        
        # Save
        filename = f'position_{label1}{label2}_projection.gif'
        filepath = os.path.join(self.output_dir, filename)
        ani.save(filepath, writer='pillow', fps=fps)
        
        plt.close(fig)
        print(f"Saved: {filepath}")
        
        return filepath
    
    def create_momentum_projection_animation(
        self,
        times: np.ndarray,
        wavefunctions: np.ndarray,
        dim1: int,
        dim2: int,
        timestep_sampling: int = 1,
        fps: int = 20,
        colormap: str = 'viridis'
    ) -> str:
        """
        Create animation of momentum distribution projected onto a 2D plane.
        """
        times = times[::timestep_sampling]
        wavefunctions = wavefunctions[::timestep_sampling]
        
        print(f"Computing {self.params.dim_labels[dim1]}-{self.params.dim_labels[dim2]} momentum projections...")
        
        projections = []
        for wf in wavefunctions:
            mom_dist = extract_momentum_distribution_nd(wf, self.params, self.use_gpu)
            proj = project_to_2d_plane(mom_dist, self.params, dim1, dim2)
            projections.append(proj)
        
        projections = np.array(projections)
        
        # Setup figure
        label1 = self.params.dim_labels[dim1]
        label2 = self.params.dim_labels[dim2]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Momentum extents
        k1 = self.momentum_grids[dim1]
        k2 = self.momentum_grids[dim2]
        extent = [k1[0], k1[-1], k2[0], k2[-1]]
        
        epsilon = 1e-12
        log_proj = np.log10(projections[0] + epsilon)
        vmin = np.percentile(log_proj[log_proj > -11], 5)
        vmax = np.max(log_proj)
        
        im = ax.imshow(
            log_proj.T,
            extent=extent,
            origin='lower',
            cmap=colormap,
            vmin=vmin,
            vmax=vmax,
            aspect='equal',
            interpolation='gaussian'
        )
        
        ax.set_xlabel(f'k_{label1} (a.u.)', fontsize=12)
        ax.set_ylabel(f'k_{label2} (a.u.)', fontsize=12)
        title = ax.set_title(f't = {times[0]:.1f} a.u.', fontsize=14)
        
        cbar = plt.colorbar(im, ax=ax, label='log₁₀(Probability)')
        
        def update(frame):
            log_proj = np.log10(projections[frame] + epsilon)
            im.set_data(log_proj.T)
            title.set_text(f't = {times[frame]:.1f} a.u.')
            return [im, title]
        
        ani = animation.FuncAnimation(
            fig, update,
            frames=len(times),
            interval=1000//fps,
            blit=False
        )
        
        filename = f'momentum_k{label1}k{label2}_projection.gif'
        filepath = os.path.join(self.output_dir, filename)
        ani.save(filepath, writer='pillow', fps=fps)
        
        plt.close(fig)
        print(f"Saved: {filepath}")
        
        return filepath
    
    def create_comprehensive_animation(
        self,
        times: np.ndarray,
        wavefunctions: np.ndarray,
        ancilla_populations: np.ndarray,
        berry_phase: Optional[np.ndarray] = None,
        timestep_sampling: int = 1,
        fps: int = 20
    ) -> str:
        """
        Create comprehensive animation with all 2D projections, populations, and Berry phase.
        """
        times = times[::timestep_sampling]
        wavefunctions = wavefunctions[::timestep_sampling]
        ancilla_populations = ancilla_populations[::timestep_sampling]
        if berry_phase is not None:
            berry_phase = berry_phase[::timestep_sampling]
        
        n_planes = len(self.plane_pairs)
        
        # Figure layout: position projections, momentum projections, populations, berry phase
        n_cols = min(3, n_planes)
        n_rows_proj = (n_planes + n_cols - 1) // n_cols
        
        fig = plt.figure(figsize=(6*n_cols, 4*(2*n_rows_proj + 2)))
        
        # Create gridspec
        n_total_rows = 2*n_rows_proj + 2
        gs = GridSpec(n_total_rows, n_cols, figure=fig, hspace=0.3, wspace=0.3)
        
        # Precompute all projections
        print("Precomputing projections for comprehensive animation...")
        position_projections = {}
        momentum_projections = {}
        
        for dim1, dim2 in self.plane_pairs:
            pos_projs = []
            mom_projs = []
            for wf in wavefunctions:
                pos_dist = extract_position_distribution_nd(wf, self.params, self.use_gpu)
                mom_dist = extract_momentum_distribution_nd(wf, self.params, self.use_gpu)
                pos_projs.append(project_to_2d_plane(pos_dist, self.params, dim1, dim2))
                mom_projs.append(project_to_2d_plane(mom_dist, self.params, dim1, dim2))
            position_projections[(dim1, dim2)] = np.array(pos_projs)
            momentum_projections[(dim1, dim2)] = np.array(mom_projs)
        
        # Setup position projection axes
        pos_axes = []
        pos_images = []
        for i, (dim1, dim2) in enumerate(self.plane_pairs):
            row = i // n_cols
            col = i % n_cols
            ax = fig.add_subplot(gs[row, col])
            
            label1 = self.params.dim_labels[dim1]
            label2 = self.params.dim_labels[dim2]
            
            x1 = self.coord_grids[dim1]
            x2 = self.coord_grids[dim2]
            extent = [x1[0], x1[-1], x2[0], x2[-1]]
            
            epsilon = 1e-12
            proj = position_projections[(dim1, dim2)][0]
            log_proj = np.log10(proj + epsilon)
            
            im = ax.imshow(log_proj.T, extent=extent, origin='lower',
                          cmap='hot', aspect='equal', interpolation='gaussian')
            ax.set_xlabel(f'{label1}')
            ax.set_ylabel(f'{label2}')
            ax.set_title(f'Position: {label1}-{label2}')
            
            pos_axes.append(ax)
            pos_images.append(im)
        
        # Setup momentum projection axes
        mom_axes = []
        mom_images = []
        for i, (dim1, dim2) in enumerate(self.plane_pairs):
            row = n_rows_proj + i // n_cols
            col = i % n_cols
            ax = fig.add_subplot(gs[row, col])
            
            label1 = self.params.dim_labels[dim1]
            label2 = self.params.dim_labels[dim2]
            
            k1 = self.momentum_grids[dim1]
            k2 = self.momentum_grids[dim2]
            extent = [k1[0], k1[-1], k2[0], k2[-1]]
            
            epsilon = 1e-12
            proj = momentum_projections[(dim1, dim2)][0]
            log_proj = np.log10(proj + epsilon)
            
            im = ax.imshow(log_proj.T, extent=extent, origin='lower',
                          cmap='viridis', aspect='equal', interpolation='gaussian')
            ax.set_xlabel(f'k_{label1}')
            ax.set_ylabel(f'k_{label2}')
            ax.set_title(f'Momentum: k_{label1}-k_{label2}')
            
            mom_axes.append(ax)
            mom_images.append(im)
        
        # Population axis
        ax_pop = fig.add_subplot(gs[2*n_rows_proj, :])
        ax_pop.set_xlim(times[0], times[-1])
        ax_pop.set_ylim(-0.05, 1.05)
        ax_pop.set_xlabel('Time (a.u.)')
        ax_pop.set_ylabel('Population')
        ax_pop.set_title('Diabatic State Populations')
        
        line_p0, = ax_pop.plot([], [], 'b-', linewidth=2, label='|0⟩')
        line_p1, = ax_pop.plot([], [], 'r-', linewidth=2, label='|1⟩')
        vline_pop = ax_pop.axvline(times[0], color='k', linestyle='--', alpha=0.5)
        ax_pop.legend(loc='upper right')
        ax_pop.grid(True, alpha=0.3)
        
        # Berry phase axis (if provided)
        if berry_phase is not None:
            ax_berry = fig.add_subplot(gs[2*n_rows_proj + 1, :])
            ax_berry.set_xlim(times[0], times[-1])
            ax_berry.set_xlabel('Time (a.u.)')
            ax_berry.set_ylabel('Berry Phase (rad)')
            ax_berry.set_title('Geometric Berry Phase')
            
            line_berry, = ax_berry.plot([], [], 'purple', linewidth=2)
            ax_berry.axhline(np.pi, color='k', linestyle='--', alpha=0.3)
            ax_berry.axhline(-np.pi, color='k', linestyle='--', alpha=0.3)
            vline_berry = ax_berry.axvline(times[0], color='k', linestyle='--', alpha=0.5)
            ax_berry.grid(True, alpha=0.3)
        
        # Time text
        time_text = fig.text(0.5, 0.98, f't = {times[0]:.1f} a.u.', 
                            ha='center', va='top', fontsize=14)
        
        epsilon = 1e-12
        
        def update(frame):
            # Update position projections
            for i, (dim1, dim2) in enumerate(self.plane_pairs):
                proj = position_projections[(dim1, dim2)][frame]
                log_proj = np.log10(proj + epsilon)
                pos_images[i].set_data(log_proj.T)
            
            # Update momentum projections
            for i, (dim1, dim2) in enumerate(self.plane_pairs):
                proj = momentum_projections[(dim1, dim2)][frame]
                log_proj = np.log10(proj + epsilon)
                mom_images[i].set_data(log_proj.T)
            
            # Update populations
            line_p0.set_data(times[:frame+1], ancilla_populations[:frame+1, 0])
            line_p1.set_data(times[:frame+1], ancilla_populations[:frame+1, 1])
            vline_pop.set_xdata([times[frame], times[frame]])
            
            # Update Berry phase
            if berry_phase is not None:
                line_berry.set_data(times[:frame+1], berry_phase[:frame+1])
                vline_berry.set_xdata([times[frame], times[frame]])
            
            # Update time text
            time_text.set_text(f't = {times[frame]:.1f} a.u.')
            
            return []
        
        ani = animation.FuncAnimation(
            fig, update,
            frames=len(times),
            interval=1000//fps,
            blit=False
        )
        
        filepath = os.path.join(self.output_dir, 'comprehensive_animation.gif')
        ani.save(filepath, writer='pillow', fps=fps)
        
        plt.close(fig)
        print(f"Saved comprehensive animation: {filepath}")
        
        return filepath


# =============================================================================
# INTEGRATION WITH CUQUANTUM SIMULATION
# =============================================================================

def create_recorder_callback(
    recorder: BatchedNDRecorder,
    params: NDSystemParameters,
    berry_calculator: Optional[BerryPhaseCalculator] = None,
    record_wavefunction: bool = True,
    record_observables: bool = True,
    record_berry: bool = True
) -> Callable:
    """
    Create a callback function for use in the simulation loop.
    
    This callback records data without blocking the GPU computation.
    
    Returns:
        Callback function: record_callback(time, statevector)
    """
    def record_callback(time: float, statevector: np.ndarray):
        """Record simulation data at the current timestep."""
        
        # Record wavefunction (async)
        if record_wavefunction:
            recorder.add_wavefunction_record(time, statevector)
        
        # Compute and record observables
        if record_observables:
            expectations, std_devs = compute_expectation_values_nd(
                statevector, params, use_gpu=True
            )
            ancilla_pops = extract_ancilla_populations(statevector, params)
            norm = np.linalg.norm(statevector)
            
            recorder.add_observable_record(
                time, expectations, std_devs, ancilla_pops, norm
            )
        
        # Record Berry phase data
        if record_berry and berry_calculator is not None:
            berry_calculator.record_trajectory_point(time, statevector)
            berry_calculator.record_overlap(time, statevector)
        
        # Periodic cleanup
        if recorder.record_count % 100 == 0:
            recorder.cleanup_finished_threads()
    
    return record_callback


def run_post_processing(
    data_dir: str,
    output_dir: str,
    params: NDSystemParameters,
    create_animations: bool = True,
    timestep_sampling: int = 1,
    fps: int = 20
):
    """
    Run complete post-processing on simulation data.
    
    This function can be called after simulation completes to:
    - Load wavefunction data
    - Create all animations
    - Compute Berry phase
    - Generate summary plots
    """
    print("="*60)
    print("Starting Post-Processing")
    print("="*60)
    
    animator = NDAnimator(params, output_dir, use_gpu=True)
    
    # Load data
    print("\nLoading wavefunction data...")
    times, wavefunctions = animator.load_wavefunction_data(data_dir)
    print(f"Loaded {len(times)} timesteps")
    
    # Compute ancilla populations
    print("Computing ancilla populations...")
    ancilla_pops = np.array([
        extract_ancilla_populations(wf, params) for wf in wavefunctions
    ])
    
    # Compute Berry phase
    print("Computing Berry phase...")
    berry_calc = BerryPhaseCalculator(params)
    for t, wf in zip(times, wavefunctions):
        berry_calc.record_trajectory_point(t, wf)
        berry_calc.record_overlap(t, wf)
    
    berry_times, berry_phase = berry_calc.calculate_trajectory_berry_phase()
    
    # Create animations
    if create_animations:
        print("\nCreating animations...")
        
        # Create projection animations for each plane
        for dim1, dim2 in animator.plane_pairs:
            animator.create_position_projection_animation(
                times, wavefunctions, dim1, dim2,
                timestep_sampling=timestep_sampling, fps=fps
            )
            animator.create_momentum_projection_animation(
                times, wavefunctions, dim1, dim2,
                timestep_sampling=timestep_sampling, fps=fps
            )
        
        # Create comprehensive animation
        animator.create_comprehensive_animation(
            times, wavefunctions, ancilla_pops, berry_phase,
            timestep_sampling=timestep_sampling, fps=fps
        )
    
    # Save Berry phase data
    berry_file = os.path.join(output_dir, 'berry_phase.txt')
    np.savetxt(
        berry_file,
        np.column_stack([berry_times, berry_phase]),
        header='time\tberry_phase_rad'
    )
    print(f"Saved Berry phase data: {berry_file}")
    
    # Create summary plots
    create_summary_plots(
        times, ancilla_pops, berry_phase, params, output_dir
    )
    
    print("\n" + "="*60)
    print("Post-Processing Complete")
    print("="*60)


def create_summary_plots(
    times: np.ndarray,
    ancilla_pops: np.ndarray,
    berry_phase: np.ndarray,
    params: NDSystemParameters,
    output_dir: str
):
    """Create summary static plots."""
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Population plot
    axes[0].plot(times, ancilla_pops[:, 0], 'b-', linewidth=2, label='|0⟩ (Lower)')
    axes[0].plot(times, ancilla_pops[:, 1], 'r-', linewidth=2, label='|1⟩ (Upper)')
    axes[0].set_ylabel('Population', fontsize=12)
    axes[0].set_title('Diabatic State Populations', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(-0.05, 1.05)
    
    # Berry phase plot
    axes[1].plot(times, berry_phase, 'purple', linewidth=2)
    axes[1].axhline(np.pi, color='k', linestyle='--', alpha=0.3, label='±π')
    axes[1].axhline(-np.pi, color='k', linestyle='--', alpha=0.3)
    axes[1].set_xlabel('Time (a.u.)', fontsize=12)
    axes[1].set_ylabel('Berry Phase (rad)', fontsize=12)
    axes[1].set_title(f'Geometric Berry Phase (Final: {berry_phase[-1]/np.pi:.3f}π)', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'summary_plots.png'), dpi=150)
    plt.close()
    print(f"Saved summary plots")


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    print("Batched cuQuantum Recorder - Test Mode")
    print("="*50)
    
    # Create test parameters for 3D system
    params = NDSystemParameters(
        qubits_per_dim=[4, 4, 4],  # 16x16x16 grid
        box_sizes=[10.0, 10.0, 10.0],
        masses=[1.0, 1.0, 1.0],
        frequencies=[0.1, 0.1, 0.1]
    )
    
    print(f"\nTest system configuration:")
    print(f"  Dimensions: {params.n_dims}")
    print(f"  Grid sizes: {params.grid_sizes}")
    print(f"  Total states: {params.n_total_states}")
    
    # Calculate optimal batch size
    batch_size = calculate_optimal_batch_size(params.n_total_qubits, params.n_dims)
    print(f"  Optimal batch size: {batch_size}")
    
    # Test recorder initialization
    output_dir = "/tmp/test_recorder"
    recorder = BatchedNDRecorder(output_dir, params, batch_size=10)
    
    # Simulate a few records
    print("\nSimulating data recording...")
    for i in range(25):
        # Create fake wavefunction
        wf = np.random.randn(params.n_total_states) + 1j * np.random.randn(params.n_total_states)
        wf /= np.linalg.norm(wf)
        
        t = i * 10.0
        recorder.add_wavefunction_record(t, wf)
        
        if (i + 1) % 10 == 0:
            stats = recorder.get_statistics()
            print(f"  Record {i+1}: {stats}")
    
    # Flush and wait
    recorder.flush_all()
    print("\nAll data flushed successfully!")
    
    # Test projection computation
    print("\nTesting projection computation...")
    wf = np.random.randn(params.n_total_states) + 1j * np.random.randn(params.n_total_states)
    wf /= np.linalg.norm(wf)
    
    pos_dist = extract_position_distribution_nd(wf, params, use_gpu=True)
    print(f"  Position distribution shape: {pos_dist.shape}")
    
    for dim1, dim2 in [(0, 1), (0, 2), (1, 2)]:
        proj = project_to_2d_plane(pos_dist, params, dim1, dim2)
        print(f"  Projection ({dim1}, {dim2}) shape: {proj.shape}")
    
    print("\nTest completed successfully!")
