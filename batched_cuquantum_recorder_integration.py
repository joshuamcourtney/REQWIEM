"""
Integration Module for Batched cuQuantum Recorder

This module provides the modified simulation loop and helper functions
to integrate the batched data recorder with the existing cuQuantum 3D 
harmonic oscillator simulation.

Usage:
    1. Import this module alongside the main simulation notebook
    2. Replace run_simulation() with run_simulation_batched()
    3. Call run_post_processing() after simulation completes
"""

import numpy as np
import cupy as cp
import os
import time
import json
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

# Import the batched recorder
from batched_cuquantum_recorder import (
    NDSystemParameters,
    BatchedNDRecorder,
    BerryPhaseCalculator,
    NDAnimator,
    extract_position_distribution_nd,
    extract_momentum_distribution_nd,
    extract_ancilla_populations,
    compute_expectation_values_nd,
    calculate_optimal_batch_size,
    get_gpu_memory_info,
    run_post_processing,
    create_recorder_callback
)


# =============================================================================
# ADAPTER: Convert SystemParameters to NDSystemParameters
# =============================================================================

def convert_to_nd_params(params) -> NDSystemParameters:
    """
    Convert the existing SystemParameters dataclass to NDSystemParameters.
    
    Args:
        params: Original SystemParameters object from the notebook
        
    Returns:
        NDSystemParameters compatible with the batched recorder
    """
    return NDSystemParameters(
        qubits_per_dim=[params.QUBITS_X, params.QUBITS_Y, params.QUBITS_Z],
        masses=[params.m_x, params.m_y, params.m_z],
        frequencies=[params.omega_x, params.omega_y, params.omega_z],
        box_sizes=[params.L_x, params.L_y, params.L_z],
        initial_positions=[params.x0, params.y0, params.z0],
        initial_momenta=[params.px_0, params.py_0, params.pz_0],
        timestep=params.timestep,
        start_time=params.start_time,
        stop_time=params.stop_time,
        hbar=params.hbar,
        diabatic_offset=params.vert,
        coupling_strength=getattr(params, 'lin_symm_break_y', 0.0)
    )


# =============================================================================
# MODIFIED SIMULATION LOOP WITH BATCHED RECORDING
# =============================================================================

def run_simulation_batched(
    params,  # Original SystemParameters
    sim,  # CuStateVecSimulator instance
    x_qubits: List[int],
    y_qubits: List[int],
    z_qubits: List[int],
    ancilla_qubit: int,
    coupled_surfaces,  # CoupledSurfaces3D instance
    evolution_step_fn,  # The evolution_step function
    output_dir: str = './simulation_output',
    record_interval: int = 1,
    record_wavefunctions: bool = True,
    verbose: bool = True
) -> Dict:
    """
    Run quantum dynamics simulation with batched data recording.
    
    This function replaces the original run_simulation() with an optimized
    version that uses asynchronous I/O to avoid slowing down GPU computation.
    
    Args:
        params: SystemParameters object
        sim: Initialized CuStateVecSimulator
        x_qubits, y_qubits, z_qubits: Qubit register assignments
        ancilla_qubit: Ancilla qubit index
        coupled_surfaces: Potential energy surface object
        evolution_step_fn: Function to call for one evolution step
        output_dir: Directory for output data
        record_interval: Record data every N steps
        record_wavefunctions: Whether to record full wavefunctions
        verbose: Print progress messages
        
    Returns:
        Dictionary containing final results and file paths
    """
    if verbose:
        print("="*60)
        print("Starting GPU-Accelerated Simulation with Batched Recording")
        print("="*60)
    
    # Convert parameters
    nd_params = convert_to_nd_params(params)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate optimal batch size based on available GPU memory
    free_mem, total_mem = get_gpu_memory_info()
    optimal_batch = calculate_optimal_batch_size(
        nd_params.n_total_qubits,
        nd_params.n_dims,
        target_memory_fraction=0.2  # Use 20% of free memory for buffering
    )
    
    if verbose:
        print(f"\nGPU Memory: {free_mem/1e9:.2f} GB free / {total_mem/1e9:.2f} GB total")
        print(f"Optimal batch size: {optimal_batch}")
    
    # Initialize recorder
    recorder = BatchedNDRecorder(
        output_dir=output_dir,
        params=nd_params,
        batch_size=optimal_batch,
        max_threads=4,
        compression=True
    )
    
    # Initialize Berry phase calculator
    berry_calc = BerryPhaseCalculator(nd_params)
    
    # Record callback
    def record_data(current_time: float):
        """Record simulation data at current timestep."""
        state = sim.get_state()
        
        # Record wavefunction (async)
        if record_wavefunctions:
            recorder.add_wavefunction_record(current_time, state)
        
        # Compute observables
        expectations, std_devs = compute_expectation_values_nd(
            state, nd_params, use_gpu=True
        )
        ancilla_pops = extract_ancilla_populations(state, nd_params)
        norm = np.linalg.norm(state)
        
        # Record observables (async)
        recorder.add_observable_record(
            current_time, expectations, std_devs, ancilla_pops, norm
        )
        
        # Record Berry phase data
        berry_calc.record_trajectory_point(current_time, state)
        berry_calc.record_overlap(current_time, state)
        
        return state, expectations, std_devs, ancilla_pops, norm
    
    # Save initial parameters
    params_dict = {
        'QUBITS_X': params.QUBITS_X,
        'QUBITS_Y': params.QUBITS_Y,
        'QUBITS_Z': params.QUBITS_Z,
        'L_x': params.L_x,
        'L_y': params.L_y,
        'L_z': params.L_z,
        'm_x': params.m_x,
        'm_y': params.m_y,
        'm_z': params.m_z,
        'omega_x': params.omega_x,
        'omega_y': params.omega_y,
        'omega_z': params.omega_z,
        'timestep': params.timestep,
        'start_time': params.start_time,
        'stop_time': params.stop_time,
        'x0': params.x0,
        'y0': params.y0,
        'z0': params.z0,
        'vert': params.vert
    }
    with open(os.path.join(output_dir, 'simulation_params.json'), 'w') as f:
        json.dump(params_dict, f, indent=2)
    
    # Record initial state
    current_time = params.start_time
    state, exp_vals, std_vals, ancilla_pops, norm = record_data(current_time)
    
    if verbose:
        print(f"\nInitial state: P0={ancilla_pops[0]:.4f}, P1={ancilla_pops[1]:.4f}")
        print(f"<x>={exp_vals[0]:.4f}, <y>={exp_vals[1]:.4f}, <z>={exp_vals[2]:.4f}")
    
    # Results for return (minimal in-memory storage)
    results = {
        'output_dir': output_dir,
        'params': params,
        'nd_params': nd_params,
        'final_time': None,
        'final_state': None,
        'final_populations': None,
        'wall_time': None
    }
    
    # Time evolution
    n_steps = int((params.stop_time - params.start_time) / params.timestep)
    start_wall_time = time.time()
    
    if verbose:
        print(f"\nRunning {n_steps} evolution steps...")
    
    # Main evolution loop
    for step in range(n_steps):
        # Evolve one timestep (GPU)
        evolution_step_fn(sim, params, x_qubits, y_qubits, z_qubits,
                         ancilla_qubit, coupled_surfaces)
        
        current_time += params.timestep
        
        # Record data at specified intervals
        if (step + 1) % record_interval == 0:
            state, exp_vals, std_vals, ancilla_pops, norm = record_data(current_time)
        
        # Progress report
        if verbose and (step + 1) % 100 == 0:
            elapsed = time.time() - start_wall_time
            steps_per_sec = (step + 1) / elapsed
            eta = (n_steps - step - 1) / steps_per_sec
            
            # Get recorder statistics
            stats = recorder.get_statistics()
            
            print(f"  Step {step+1}/{n_steps}: t={current_time:.1f}, "
                  f"P0={ancilla_pops[0]:.4f}, <x>={exp_vals[0]:.3f}, "
                  f"({steps_per_sec:.1f} steps/s, ETA: {eta:.0f}s, "
                  f"pending: {stats['pending_wavefunction']})")
        
        # Periodic cleanup of finished I/O threads
        if (step + 1) % 50 == 0:
            recorder.cleanup_finished_threads()
    
    # Flush all remaining data
    if verbose:
        print("\nFlushing remaining data to disk...")
    recorder.flush_all()
    
    total_time = time.time() - start_wall_time
    
    # Compute and save final Berry phase
    berry_times, berry_phase = berry_calc.calculate_trajectory_berry_phase()
    np.savetxt(
        os.path.join(output_dir, 'berry_phase_trajectory.txt'),
        np.column_stack([berry_times, berry_phase]),
        header='time\tberry_phase_rad'
    )
    
    # Try to get overlap-based Berry phase too
    try:
        _, berry_overlap, total_phase, dyn_phase = berry_calc.calculate_overlap_berry_phase()
        np.savetxt(
            os.path.join(output_dir, 'berry_phase_overlap.txt'),
            np.column_stack([berry_times, berry_overlap, total_phase, dyn_phase]),
            header='time\tberry_phase\ttotal_phase\tdynamical_phase'
        )
    except Exception as e:
        print(f"Warning: Could not compute overlap Berry phase: {e}")
    
    if verbose:
        print(f"\n" + "="*60)
        print(f"Simulation completed in {total_time:.2f} seconds")
        print(f"Average: {n_steps/total_time:.1f} steps/second")
        print(f"Total records: {recorder.record_count}")
        print(f"Output directory: {output_dir}")
        print(f"Final Berry phase: {berry_phase[-1]/np.pi:.3f}π")
        print("="*60)
    
    # Store final results
    results['final_time'] = current_time
    results['final_state'] = sim.get_state()
    results['final_populations'] = ancilla_pops
    results['wall_time'] = total_time
    results['berry_phase_final'] = berry_phase[-1]
    
    return results


# =============================================================================
# POST-PROCESSING WRAPPER
# =============================================================================

def run_post_processing_wrapper(
    results: Dict,
    animation_output_dir: Optional[str] = None,
    create_animations: bool = True,
    timestep_sampling: int = 1,
    fps: int = 20
):
    """
    Wrapper to run post-processing on simulation results.
    
    Args:
        results: Results dictionary from run_simulation_batched
        animation_output_dir: Directory for animations (default: results['output_dir']/animations)
        create_animations: Whether to create animations
        timestep_sampling: Sample every N timesteps for animations
        fps: Animation frames per second
    """
    data_dir = results['output_dir']
    nd_params = results['nd_params']
    
    if animation_output_dir is None:
        animation_output_dir = os.path.join(data_dir, 'animations')
    
    run_post_processing(
        data_dir=data_dir,
        output_dir=animation_output_dir,
        params=nd_params,
        create_animations=create_animations,
        timestep_sampling=timestep_sampling,
        fps=fps
    )


# =============================================================================
# QUICK ANALYSIS FUNCTIONS
# =============================================================================

def quick_load_observables(output_dir: str) -> Dict[str, np.ndarray]:
    """
    Quickly load observable data from a simulation.
    
    Args:
        output_dir: Simulation output directory
        
    Returns:
        Dictionary with observable arrays
    """
    obs_file = os.path.join(output_dir, 'observables.txt')
    
    # Read header
    with open(obs_file, 'r') as f:
        header = f.readline().strip().split('\t')
    
    # Load data
    data = np.loadtxt(obs_file, skiprows=1)
    
    # Build dictionary
    result = {}
    for i, col_name in enumerate(header):
        result[col_name] = data[:, i]
    
    return result


def quick_load_berry_phase(output_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quickly load Berry phase data from a simulation.
    
    Returns:
        (times, berry_phase)
    """
    berry_file = os.path.join(output_dir, 'berry_phase_trajectory.txt')
    data = np.loadtxt(berry_file)
    return data[:, 0], data[:, 1]


def quick_plot_populations(output_dir: str, save: bool = True):
    """Quick plot of diabatic state populations."""
    import matplotlib.pyplot as plt
    
    obs = quick_load_observables(output_dir)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(obs['time'], obs['P_ancilla_0'], 'b-', linewidth=2, label='|0⟩')
    ax.plot(obs['time'], obs['P_ancilla_1'], 'r-', linewidth=2, label='|1⟩')
    ax.set_xlabel('Time (a.u.)', fontsize=12)
    ax.set_ylabel('Population', fontsize=12)
    ax.set_title('Diabatic State Populations', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    
    if save:
        plt.savefig(os.path.join(output_dir, 'populations.png'), dpi=150)
    
    plt.show()


def quick_plot_trajectory(output_dir: str, dims: Tuple[int, int] = (0, 1), save: bool = True):
    """Quick plot of wavepacket trajectory in specified plane."""
    import matplotlib.pyplot as plt
    
    obs = quick_load_observables(output_dir)
    
    # Get dimension labels
    dim_labels = ['x', 'y', 'z', 'w', 'v', 'u']
    label1 = dim_labels[dims[0]]
    label2 = dim_labels[dims[1]]
    
    # Get position data
    pos1 = obs[f'<{label1}>']
    pos2 = obs[f'<{label2}>']
    times = obs['time']
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Color by time
    scatter = ax.scatter(pos1, pos2, c=times, cmap='viridis', s=2, alpha=0.7)
    ax.plot(pos1[0], pos2[0], 'go', markersize=10, label='Start')
    ax.plot(pos1[-1], pos2[-1], 'ro', markersize=10, label='End')
    ax.plot(0, 0, 'k*', markersize=15, label='Origin')
    
    ax.set_xlabel(f'{label1} (a.u.)', fontsize=12)
    ax.set_ylabel(f'{label2} (a.u.)', fontsize=12)
    ax.set_title(f'Wavepacket Trajectory in {label1}-{label2} plane', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    plt.colorbar(scatter, ax=ax, label='Time (a.u.)')
    plt.tight_layout()
    
    if save:
        plt.savefig(os.path.join(output_dir, f'trajectory_{label1}{label2}.png'), dpi=150)
    
    plt.show()


# =============================================================================
# EXAMPLE: Modified run_simulation from notebook
# =============================================================================

def example_modified_simulation():
    """
    Example showing how to modify the notebook's run_simulation function.
    
    This is the code you would paste into the notebook to replace the
    existing run_simulation function.
    """
    example_code = '''
# ==================== MODIFIED run_simulation ====================
# Replace the existing run_simulation function with this version

from batched_cuquantum_recorder_integration import (
    run_simulation_batched, 
    run_post_processing_wrapper,
    quick_plot_populations,
    quick_plot_trajectory
)

def run_simulation(params, 
                   use_jahn_teller: bool = True,
                   initial_superposition: bool = False,
                   record_interval: int = 1,
                   verbose: bool = True,
                   output_dir: str = './simulation_output') -> Dict:
    """
    Run the full quantum dynamics simulation with batched recording.
    """
    if verbose:
        print("="*60)
        print("Starting GPU-accelerated Quantum Dynamics Simulation")
        print("="*60)
    
    # Initialize simulator
    sim = CuStateVecSimulator(params.n_total_qubits)
    
    # Define qubit registers
    x_qubits = list(range(params.QUBITS_X))
    y_qubits = list(range(params.QUBITS_X, params.QUBITS_X + params.QUBITS_Y))
    z_qubits = list(range(params.QUBITS_X + params.QUBITS_Y, params.n_spatial_qubits))
    ancilla_qubit = params.n_spatial_qubits
    
    if verbose:
        print(f"\\nQubit layout:")
        print(f"  X register: qubits {x_qubits}")
        print(f"  Y register: qubits {y_qubits}")
        print(f"  Z register: qubits {z_qubits}")
        print(f"  Ancilla: qubit {ancilla_qubit}")
    
    # Initialize state
    initialize_state(sim, params, ancilla_qubit, initial_superposition)

    ci_params = [
        params.k_x, params.k_y, params.k_z, 
        params.x0, params.y0, params.z0, 
        params.vert
    ]
    
    # Create potential
    coupled_surfaces = CoupledHarmonicOscillators3D_GPU(
        params=ci_params, 
        dx=params.dx, dy=params.dy, dz=params.dz, 
        QUBITS_X=params.QUBITS_X, 
        QUBITS_Y=params.QUBITS_Y, 
        QUBITS_Z=params.QUBITS_Z,
        d_x=params.d_x, d_y=params.d_y, d_z=params.d_z
    )
    
    # Run with batched recording
    results = run_simulation_batched(
        params=params,
        sim=sim,
        x_qubits=x_qubits,
        y_qubits=y_qubits,
        z_qubits=z_qubits,
        ancilla_qubit=ancilla_qubit,
        coupled_surfaces=coupled_surfaces,
        evolution_step_fn=evolution_step,
        output_dir=output_dir,
        record_interval=record_interval,
        record_wavefunctions=True,
        verbose=verbose
    )
    
    return results


# ==================== RUN SIMULATION ====================
# Example usage:

results = run_simulation(
    params,
    use_jahn_teller=True,
    initial_superposition=False,
    record_interval=1,  # Record every step
    output_dir='./my_simulation_output'
)

# ==================== POST-PROCESSING ====================
# Create animations after simulation completes:

run_post_processing_wrapper(
    results,
    create_animations=True,
    timestep_sampling=5,  # Use every 5th frame for animations
    fps=20
)

# ==================== QUICK ANALYSIS ====================
# Quick plots:

quick_plot_populations(results['output_dir'])
quick_plot_trajectory(results['output_dir'], dims=(0, 1))  # x-y plane
quick_plot_trajectory(results['output_dir'], dims=(0, 2))  # x-z plane
'''
    print(example_code)


# =============================================================================
# MEMORY-EFFICIENT STREAMING ANIMATION
# =============================================================================

def create_streaming_animation(
    output_dir: str,
    params,  # Original SystemParameters
    dim1: int = 0,
    dim2: int = 1,
    space: str = 'position',
    timestep_sampling: int = 1,
    fps: int = 20,
    max_frames_in_memory: int = 100
) -> str:
    """
    Create animation by streaming data from disk.
    
    This is memory-efficient for very large simulations where loading
    all wavefunctions at once would exhaust GPU memory.
    
    Args:
        output_dir: Simulation output directory
        params: System parameters
        dim1, dim2: Dimensions for 2D projection
        space: 'position' or 'momentum'
        timestep_sampling: Sample every N timesteps
        fps: Animation frames per second
        max_frames_in_memory: Maximum frames to hold in memory
        
    Returns:
        Path to saved animation
    """
    import glob
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    
    nd_params = convert_to_nd_params(params)
    
    # Find all wavefunction batch files
    pattern = os.path.join(output_dir, 'wavefunction_batch_*.npz')
    batch_files = sorted(glob.glob(pattern))
    
    if not batch_files:
        raise FileNotFoundError(f"No wavefunction files found in {output_dir}")
    
    print(f"Found {len(batch_files)} batch files")
    
    # Get total number of timesteps and create frame mapping
    frame_info = []  # List of (batch_file, index_in_batch, time)
    
    for bf in batch_files:
        data = np.load(bf)
        times = data['times']
        for i, t in enumerate(times):
            frame_info.append((bf, i, t))
    
    # Sort by time
    frame_info.sort(key=lambda x: x[2])
    
    # Apply sampling
    frame_info = frame_info[::timestep_sampling]
    n_frames = len(frame_info)
    
    print(f"Total frames after sampling: {n_frames}")
    
    # Setup figure
    dim_labels = ['x', 'y', 'z', 'w', 'v', 'u']
    label1 = dim_labels[dim1]
    label2 = dim_labels[dim2]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Coordinate extents
    coord_grids = nd_params.get_coordinate_grids()
    mom_grids = nd_params.get_momentum_grids()
    
    if space == 'position':
        x1 = coord_grids[dim1]
        x2 = coord_grids[dim2]
        cmap = 'hot'
        title_prefix = 'Position'
        xlabel = f'{label1} (a.u.)'
        ylabel = f'{label2} (a.u.)'
    else:
        x1 = mom_grids[dim1]
        x2 = mom_grids[dim2]
        cmap = 'viridis'
        title_prefix = 'Momentum'
        xlabel = f'k_{label1} (a.u.)'
        ylabel = f'k_{label2} (a.u.)'
    
    extent = [x1[0], x1[-1], x2[0], x2[-1]]
    
    # Load first frame for initialization
    bf, idx, t = frame_info[0]
    data = np.load(bf)
    wf = data['wavefunctions'][idx]
    
    if space == 'position':
        dist = extract_position_distribution_nd(wf, nd_params, use_gpu=True)
    else:
        dist = extract_momentum_distribution_nd(wf, nd_params, use_gpu=True)
    
    from batched_cuquantum_recorder import project_to_2d_plane
    proj = project_to_2d_plane(dist, nd_params, dim1, dim2)
    
    epsilon = 1e-12
    log_proj = np.log10(proj + epsilon)
    
    im = ax.imshow(
        log_proj.T,
        extent=extent,
        origin='lower',
        cmap=cmap,
        aspect='equal',
        interpolation='gaussian'
    )
    
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    title = ax.set_title(f'{title_prefix}: t = {t:.1f} a.u.', fontsize=14)
    plt.colorbar(im, ax=ax, label='log₁₀(Probability)')
    
    # Cache for loaded batches
    cache = {}
    max_cache_size = max(1, max_frames_in_memory // 50)
    
    def get_wavefunction(frame_idx):
        """Get wavefunction for a frame, using cache."""
        bf, idx, t = frame_info[frame_idx]
        
        if bf not in cache:
            # Clear cache if too large
            if len(cache) >= max_cache_size:
                # Remove oldest entry
                oldest = next(iter(cache))
                del cache[oldest]
            
            cache[bf] = np.load(bf)
        
        return cache[bf]['wavefunctions'][idx], t
    
    def update(frame):
        wf, t = get_wavefunction(frame)
        
        if space == 'position':
            dist = extract_position_distribution_nd(wf, nd_params, use_gpu=True)
        else:
            dist = extract_momentum_distribution_nd(wf, nd_params, use_gpu=True)
        
        proj = project_to_2d_plane(dist, nd_params, dim1, dim2)
        log_proj = np.log10(proj + epsilon)
        
        im.set_data(log_proj.T)
        title.set_text(f'{title_prefix}: t = {t:.1f} a.u.')
        
        return [im, title]
    
    ani = animation.FuncAnimation(
        fig, update,
        frames=n_frames,
        interval=1000//fps,
        blit=False
    )
    
    # Save
    anim_dir = os.path.join(output_dir, 'animations')
    os.makedirs(anim_dir, exist_ok=True)
    
    filename = f'{space}_{label1}{label2}_streaming.gif'
    filepath = os.path.join(anim_dir, filename)
    
    print(f"Saving animation to {filepath}...")
    ani.save(filepath, writer='pillow', fps=fps)
    
    plt.close(fig)
    print(f"Animation saved: {filepath}")
    
    return filepath


# =============================================================================
# USAGE INSTRUCTIONS
# =============================================================================

if __name__ == "__main__":
    print("="*70)
    print("Batched cuQuantum Recorder - Integration Module")
    print("="*70)
    print("""
This module provides integration with the existing cuQuantum 3D harmonic 
oscillator simulation notebook.

KEY FUNCTIONS:
--------------
1. run_simulation_batched()
   - Replaces the original run_simulation() function
   - Uses asynchronous I/O for minimal impact on GPU performance
   - Records wavefunctions, observables, and Berry phase

2. run_post_processing_wrapper()
   - Creates all animations after simulation completes
   - Generates position and momentum projections for all 2D planes
   - Computes comprehensive Berry phase analysis

3. create_streaming_animation()
   - Memory-efficient animation creation
   - Streams data from disk for very large simulations

4. Quick analysis functions:
   - quick_load_observables(): Load observable data
   - quick_load_berry_phase(): Load Berry phase data
   - quick_plot_populations(): Plot diabatic populations
   - quick_plot_trajectory(): Plot wavepacket trajectory

USAGE IN NOTEBOOK:
-----------------
1. Copy batched_cuquantum_recorder.py to your working directory

2. Copy this integration file (batched_cuquantum_recorder_integration.py)

3. In your notebook, add:
   
   from batched_cuquantum_recorder_integration import (
       run_simulation_batched,
       run_post_processing_wrapper,
       quick_plot_populations,
       quick_plot_trajectory
   )

4. Initialize your simulator and surfaces as usual

5. Call run_simulation_batched() instead of run_simulation()

6. After simulation, call run_post_processing_wrapper() to create animations

See example_modified_simulation() for complete code example.
""")
    
    # Print example code
    print("\nEXAMPLE CODE:")
    print("-"*70)
    example_modified_simulation()
