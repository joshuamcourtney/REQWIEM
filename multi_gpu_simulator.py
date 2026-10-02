import numpy as np
import cupy as cp
import warnings

from cuquantum.bindings import custatevec as cusv

# Constants (must match main script)
CUDA_C_64F = 5
COMPUTE_64F = int(cusv.ComputeType.COMPUTE_64F)
MATRIX_LAYOUT_ROW = int(cusv.MatrixLayout.ROW)


# ═════════════════════════════════════════════════════════════════════════════
#  MULTI-GPU SIMULATOR
# ═════════════════════════════════════════════════════════════════════════════

class MultiGPUCuStateVecSimulator:
    """
    Distributes 2^n_qubits amplitudes across 2^k GPUs.

    The top k physical bits determine which GPU holds each amplitude.
    Gates targeting global bits trigger automatic swap_index_bits calls.
    The gate API (x, h, p, rx, cx, cp, crx, mcp, swap, apply_matrix)
    is identical to CuStateVecSimulator.
    """

    def __init__(self, n_qubits: int, n_gpus: int = None):
        if n_gpus is None:
            n_gpus = cp.cuda.runtime.getDeviceCount()
        assert n_gpus > 0 and (n_gpus & (n_gpus - 1)) == 0, \
            f"n_gpus must be a power of 2, got {n_gpus}"

        self.n_qubits = n_qubits
        self.n_gpus = n_gpus
        self.n_global_bits = int(np.log2(n_gpus))
        self.n_local_bits = n_qubits - self.n_global_bits
        self.n_states = 2 ** n_qubits
        self.sub_sv_size = 2 ** self.n_local_bits

        # ── Qubit permutation tracking ──
        # _log2phys[logical] = physical bit position
        # _phys2log[physical] = logical qubit index
        self._log2phys = list(range(n_qubits))
        self._phys2log = list(range(n_qubits))

        # ── Per-GPU resources ──
        self.handles = []
        self.sub_svs = []
        self._X_gpus = []
        self._H_gpus = []
        self._mat2_gpus = []

        for i in range(n_gpus):
            cp.cuda.Device(i).use()
            h = cusv.create()
            sv = cp.zeros(self.sub_sv_size, dtype=cp.complex128)
            self.handles.append(h)
            self.sub_svs.append(sv)
            self._X_gpus.append(
                cp.array([[0, 1], [1, 0]], dtype=cp.complex128))
            self._H_gpus.append(
                cp.array([[1, 1], [1, -1]], dtype=cp.complex128) / np.sqrt(2))
            self._mat2_gpus.append(
                cp.zeros((2, 2), dtype=cp.complex128))

        # ── Pre-allocated numpy arrays for cusv calls ──
        self._targets_1 = np.zeros(1, dtype=np.int32)
        self._controls_0 = np.array([], dtype=np.int32)
        self._cv_0 = np.array([], dtype=np.int32)
        self._controls_1 = np.zeros(1, dtype=np.int32)
        self._cv_1 = np.ones(1, dtype=np.int32)
        self._controls_2 = np.zeros(2, dtype=np.int32)
        self._cv_2 = np.ones(2, dtype=np.int32)
        self._controls_3 = np.zeros(3, dtype=np.int32)
        self._cv_3 = np.ones(3, dtype=np.int32)

        # ── Enable P2P access (NVLink / NVSwitch) ──
        for i in range(n_gpus):
            cp.cuda.Device(i).use()
            for j in range(n_gpus):
                if i != j:
                    try:
                        cp.cuda.runtime.deviceEnablePeerAccess(j)
                    except cp.cuda.runtime.CUDARuntimeError:
                        pass  # already enabled or not supported

        # ── Init |0⟩ on GPU 0 ──
        cp.cuda.Device(0).use()
        self.sub_svs[0][0] = 1.0

        mem_per_gpu = self.sub_sv_size * 16 / 1e9
        print(f"MultiGPU Simulator: {n_qubits} qubits on {n_gpus} GPUs")
        print(f"  {self.sub_sv_size:,} amplitudes/GPU "
              f"({mem_per_gpu:.3f} GB/GPU)")
        print(f"  Global bits: physical [{self.n_local_bits}, "
              f"{n_qubits})  Local bits: [0, {self.n_local_bits})")

    def __del__(self):
        for h in getattr(self, 'handles', []):
            try:
                cusv.destroy(h)
            except Exception:
                pass

    # ─────────────────────────────────────────────────────────────────────
    #  PERMUTATION MANAGEMENT
    # ─────────────────────────────────────────────────────────────────────

    def _is_global(self, phys_bit: int) -> bool:
        return phys_bit >= self.n_local_bits

    def _swap_physical_bits(self, pairs):
            """
            Swap local ↔ global physical bit positions via chunked P2P.
    
            For local_bit b, the sub-SV has the layout:
                [group0_bit0 (2^b)] [group0_bit1 (2^b)]
                [group1_bit0 (2^b)] [group1_bit1 (2^b)] ...
    
            We swap g0's bit=1 blocks with g1's bit=0 blocks,
            where g1 = g0 ^ (1 << gbit).
    
            Peak temp: 1 GB (one chunk buffer on one GPU).
            """
            if not pairs:
                return
    
            CHUNK = 1 << 26          # 64M elements ≈ 1 GB
            ITEMSIZE = 16             # complex128
    
            for local_bit, global_phys in pairs:
                gbit = global_phys - self.n_local_bits
                block = 1 << local_bit
                stride = block << 1
                n_groups = self.sub_sv_size // stride
    
                for g0 in range(self.n_gpus):
                    if (g0 >> gbit) & 1:
                        continue
                    g1 = g0 ^ (1 << gbit)
    
                    for grp in range(n_groups):
                        base = grp * stride
                        for off in range(0, block, CHUNK):
                            n = min(CHUNK, block - off)
                            nb = n * ITEMSIZE
    
                            p0 = (self.sub_svs[g0].data.ptr
                                  + (base + block + off) * ITEMSIZE)
                            p1 = (self.sub_svs[g1].data.ptr
                                  + (base + off) * ITEMSIZE)
    
                            # tmp (on g0) ← g0[bit=1]
                            cp.cuda.Device(g0).use()
                            tmp = cp.empty(n, dtype=cp.complex128)
                            cp.cuda.runtime.memcpy(
                                tmp.data.ptr, p0, nb, 3)   # D2D
    
                            # g0[bit=1] ← g1[bit=0]  (P2P, synchronous)
                            cp.cuda.runtime.memcpyPeer(
                                p0, g0, p1, g1, nb)
    
                            # g1[bit=0] ← tmp          (P2P)
                            cp.cuda.runtime.memcpyPeer(
                                p1, g1, tmp.data.ptr, g0, nb)
    
                            del tmp
    
                    cp.cuda.Device(g0).use()
                    cp.cuda.Stream.null.synchronize()
                    cp.cuda.Device(g1).use()
                    cp.cuda.Stream.null.synchronize()
    
                for g in range(self.n_gpus):
                    cp.cuda.Device(g).use()
                    cp.get_default_memory_pool().free_all_blocks()

    def _ensure_all_local(self, logical_qubits):
        """
        Ensure every logical qubit in the list is mapped to a local
        physical bit.  Returns the physical bit indices.

        If any are global, finds unused local bits and swaps them,
        updating the permutation.
        """
        phys_bits = [self._log2phys[q] for q in logical_qubits]
        global_items = [(q, p) for q, p in zip(logical_qubits, phys_bits)
                        if self._is_global(p)]

        if not global_items:
            return phys_bits

        used_phys = set(phys_bits)

        # ── FIX 2 ──────────────────────────────────────────────────────
        # Prefer high-numbered local bits as swap targets.
        # When the ancilla (highest qubit) is swapped in, this displaces
        # a high x3 qubit rather than x0[0].  Since the on-diagonal
        # potential processes modes x0→x1→x2→x3 in order, displacing
        # a high x3 qubit delays the cascade until the end of the
        # potential section, reducing total swap count per Trotter step.
        # Original code used range(self.n_local_bits) (low bits first).
        available_local = [p for p in range(self.n_local_bits - 1, -1, -1)
                           if p not in used_phys]
        # ── END FIX 2 ──────────────────────────────────────────────────

        swap_pairs = []
        for log_q, glob_phys in global_items:
            if not available_local:
                raise RuntimeError(
                    f"No free local bits to swap global bit {glob_phys} "
                    f"(logical qubit {log_q})")
            local_phys = available_local.pop(0)
            swap_pairs.append((local_phys, glob_phys))

            # Update permutation tables
            other_log = self._phys2log[local_phys]
            self._log2phys[log_q] = local_phys
            self._log2phys[other_log] = glob_phys
            self._phys2log[local_phys] = log_q
            self._phys2log[glob_phys] = other_log

        self._swap_physical_bits(swap_pairs)

        return [self._log2phys[q] for q in logical_qubits]

    def restore_permutation(self):
            max_iters = self.n_qubits
            for _ in range(max_iters):
                # ── Phase 1: fix global slots holding local qubits ──
                pairs = []
                used_global_slots = set()
                used_local_slots = set()
    
                for phys_g in range(self.n_local_bits, self.n_qubits):
                    log_q = self._phys2log[phys_g]
                    if log_q == phys_g:
                        continue
                    home = log_q
                    if (self._is_global(home)
                            or home in used_local_slots
                            or phys_g in used_global_slots):
                        continue
                    pairs.append((home, phys_g))
                    used_local_slots.add(home)
                    used_global_slots.add(phys_g)
    
                if pairs:
                    self._swap_physical_bits(pairs)
                    for local_home, global_phys in pairs:
                        log_going_home = self._phys2log[global_phys]
                        log_displaced = self._phys2log[local_home]
                        self._log2phys[log_going_home] = local_home
                        self._log2phys[log_displaced] = global_phys
                        self._phys2log[local_home] = log_going_home
                        self._phys2log[global_phys] = log_displaced
                    continue  # re-check from the top
    
                # ── Phase 2: fix global qubits swapped with each other ──
                # Find pairs of global slots where each holds the other's qubit
                global_displaced = []
                for phys_g in range(self.n_local_bits, self.n_qubits):
                    log_q = self._phys2log[phys_g]
                    if log_q != phys_g:
                        global_displaced.append((phys_g, log_q))
    
                if not global_displaced:
                    break  # everything is home
    
                # Use a 3-swap rotation through a scratch local bit:
                #   L ↔ G1, then L ↔ G2, then L ↔ G1
                # This cycles: G1→L→G2→G1 (net effect: swap G1 and G2)
                phys_a, log_a = global_displaced[0]
                phys_b = self._log2phys[phys_a]  # where phys_a's native qubit is
    
                # Pick a scratch local bit not involved in the displacement
                involved = {phys_a, phys_b, log_a, self._phys2log[phys_b]}
                scratch = None
                for p in range(self.n_local_bits - 1, -1, -1):
                    if p not in involved and self._phys2log[p] not in involved:
                        scratch = p
                        break
                if scratch is None:
                    warnings.warn("restore_permutation: no scratch bit available")
                    break
    
                # 3-swap rotation: swap(scratch, phys_a), swap(scratch, phys_b), swap(scratch, phys_a)
                for gp in [phys_a, phys_b, phys_a]:
                    self._swap_physical_bits([(scratch, gp)])
                    log_at_scratch = self._phys2log[scratch]
                    log_at_global = self._phys2log[gp]
                    self._log2phys[log_at_scratch] = gp
                    self._log2phys[log_at_global] = scratch
                    self._phys2log[scratch] = log_at_global
                    self._phys2log[gp] = log_at_scratch
    
                # Loop back to check if more fixes needed
    
            # Verify
            if self._log2phys != list(range(self.n_qubits)):
                warnings.warn(
                    "restore_permutation: residual permutation after all swaps. "
                    f"Displacements: "
                    f"{[(q, self._log2phys[q]) for q in range(self.n_qubits) if self._log2phys[q] != q]}"
                )
    def _apply_on_all_gpus(self, mat_gpu_list, phys_target,
                           phys_controls=None, cv=None):
        """
        Apply a 2×2 gate on all GPUs independently.
        All qubit indices must be LOCAL physical bits.
        """
        self._targets_1[0] = phys_target
        n_ctrl = 0 if phys_controls is None else len(phys_controls)

        if n_ctrl == 0:
            ctrl_arr = self._controls_0
            cv_arr = self._cv_0
        elif n_ctrl == 1:
            self._controls_1[0] = phys_controls[0]
            ctrl_arr = self._controls_1
            cv_arr = cv if cv is not None else self._cv_1
        elif n_ctrl == 2:
            self._controls_2[0] = phys_controls[0]
            self._controls_2[1] = phys_controls[1]
            ctrl_arr = self._controls_2
            cv_arr = cv if cv is not None else self._cv_2
        elif n_ctrl == 3:
            self._controls_3[0] = phys_controls[0]
            self._controls_3[1] = phys_controls[1]
            self._controls_3[2] = phys_controls[2]
            ctrl_arr = self._controls_3
            cv_arr = cv if cv is not None else self._cv_3
        else:
            ctrl_arr = np.array(phys_controls, dtype=np.int32)
            cv_arr = (cv if cv is not None
                      else np.ones(n_ctrl, dtype=np.int32))

        for g in range(self.n_gpus):
            cp.cuda.Device(g).use()
            if n_ctrl == 0:
                cusv.apply_matrix(
                    self.handles[g], self.sub_svs[g].data.ptr,
                    CUDA_C_64F, self.n_local_bits,
                    mat_gpu_list[g].data.ptr, CUDA_C_64F,
                    MATRIX_LAYOUT_ROW, 0,
                    self._targets_1, 1,
                    ctrl_arr, cv_arr,
                    0, COMPUTE_64F, 0, 0)
            else:
                cusv.apply_matrix(
                    self.handles[g], self.sub_svs[g].data.ptr,
                    CUDA_C_64F, self.n_local_bits,
                    mat_gpu_list[g].data.ptr, CUDA_C_64F,
                    MATRIX_LAYOUT_ROW, 0,
                    self._targets_1, 1,
                    ctrl_arr, cv_arr, n_ctrl,
                    COMPUTE_64F, 0, 0)

    def _write_parametric_mat(self, row0, row1):
        """Write a 2×2 matrix to scratch buffers on all GPUs."""
        for g in range(self.n_gpus):
            cp.cuda.Device(g).use()
            m = self._mat2_gpus[g]
            m[0, 0] = row0[0]
            m[0, 1] = row0[1]
            m[1, 0] = row1[0]
            m[1, 1] = row1[1]

    # ─────────────────────────────────────────────────────────────────────
    #  PUBLIC GATE API  (identical signatures to CuStateVecSimulator)
    # ─────────────────────────────────────────────────────────────────────

    def x(self, target: int):
        [p] = self._ensure_all_local([target])
        self._apply_on_all_gpus(self._X_gpus, p)

    def h(self, target: int):
        [p] = self._ensure_all_local([target])
        self._apply_on_all_gpus(self._H_gpus, p)

    def p(self, theta: float, target: int):
        [p] = self._ensure_all_local([target])
        eith = np.exp(1j * theta)
        self._write_parametric_mat([1.0, 0.0], [0.0, eith])
        self._apply_on_all_gpus(self._mat2_gpus, p)

    def rx(self, theta: float, target: int):
        if abs(theta) < 1e-15:
            return
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        self._write_parametric_mat([c, -1j * s], [-1j * s, c])
        [p] = self._ensure_all_local([target])
        self._apply_on_all_gpus(self._mat2_gpus, p)

    def cx(self, control: int, target: int):
        phys = self._ensure_all_local([control, target])
        self._apply_on_all_gpus(self._X_gpus, phys[1],
                                phys_controls=[phys[0]])

    def cp(self, theta: float, control: int, target: int):
        if abs(theta) < 1e-15:
            return
        eith = np.exp(1j * theta)
        self._write_parametric_mat([1.0, 0.0], [0.0, eith])
        phys = self._ensure_all_local([control, target])
        self._apply_on_all_gpus(self._mat2_gpus, phys[1],
                                phys_controls=[phys[0]])

    def crx(self, theta: float, control: int, target: int):
        if abs(theta) < 1e-15:
            return
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        self._write_parametric_mat([c, -1j * s], [-1j * s, c])
        phys = self._ensure_all_local([control, target])
        self._apply_on_all_gpus(self._mat2_gpus, phys[1],
                                phys_controls=[phys[0]])

    def swap(self, q1: int, q2: int):
        self.cx(q1, q2)
        self.cx(q2, q1)
        self.cx(q1, q2)

    def mcp(self, theta: float, num_controls: int, qubit_list):
        if abs(theta) < 1e-15:
            return
        target = qubit_list[-1]
        controls = list(qubit_list[:-1])
        all_log = controls + [target]
        phys = self._ensure_all_local(all_log)
        eith = np.exp(1j * theta)
        self._write_parametric_mat([1.0, 0.0], [0.0, eith])
        self._apply_on_all_gpus(
            self._mat2_gpus, phys[-1], phys_controls=phys[:-1])

    def apply_matrix(self, matrix, targets, controls=None,
                     control_values=None):
        """General fallback (allocates per call — use named gates when possible)."""
        all_log = list(targets) + (list(controls) if controls else [])
        phys = self._ensure_all_local(all_log)
        phys_t = phys[:len(targets)]
        phys_c = phys[len(targets):] if controls else None

        mat_np = np.asarray(matrix, dtype=np.complex128, order='C')
        mat_gpus = []
        for g in range(self.n_gpus):
            cp.cuda.Device(g).use()
            mat_gpus.append(cp.asarray(mat_np))

        targets_arr = np.array(phys_t, dtype=np.int32)
        n_t = len(phys_t)

        if phys_c is None or len(phys_c) == 0:
            for g in range(self.n_gpus):
                cp.cuda.Device(g).use()
                cusv.apply_matrix(
                    self.handles[g], self.sub_svs[g].data.ptr,
                    CUDA_C_64F, self.n_local_bits,
                    mat_gpus[g].data.ptr, CUDA_C_64F,
                    MATRIX_LAYOUT_ROW, 0,
                    targets_arr, n_t,
                    self._controls_0, self._cv_0,
                    0, COMPUTE_64F, 0, 0)
        else:
            controls_arr = np.array(phys_c, dtype=np.int32)
            n_c = len(phys_c)
            if control_values is None:
                cv = np.ones(n_c, dtype=np.int32)
            else:
                cv = np.array(control_values, dtype=np.int32)
            for g in range(self.n_gpus):
                cp.cuda.Device(g).use()
                cusv.apply_matrix(
                    self.handles[g], self.sub_svs[g].data.ptr,
                    CUDA_C_64F, self.n_local_bits,
                    mat_gpus[g].data.ptr, CUDA_C_64F,
                    MATRIX_LAYOUT_ROW, 0,
                    targets_arr, n_t,
                    controls_arr, cv, n_c,
                    COMPUTE_64F, 0, 0)

    # ─────────────────────────────────────────────────────────────────────
    #  STATE ACCESS (expensive — analysis only)
    # ─────────────────────────────────────────────────────────────────────

    def set_state(self, amplitudes):
        """Distribute a full state vector across GPUs."""
        arr = np.asarray(amplitudes, dtype=np.complex128)
        assert len(arr) == self.n_states
        self.restore_permutation()
        for g in range(self.n_gpus):
            start = g * self.sub_sv_size
            end = start + self.sub_sv_size
            cp.cuda.Device(g).use()
            self.sub_svs[g][:] = cp.asarray(arr[start:end])

    def get_state(self):
        """Gather full state onto CPU. EXPENSIVE at 33 qubits (137 GB)."""
        self.restore_permutation()
        full = np.empty(self.n_states, dtype=np.complex128)
        for g in range(self.n_gpus):
            cp.cuda.Device(g).use()
            start = g * self.sub_sv_size
            full[start:start + self.sub_sv_size] = cp.asnumpy(
                self.sub_svs[g])
        return full

    @property
    def state(self):
        self.restore_permutation()
        cp.cuda.Device(0).use()
        full = cp.empty(self.n_states, dtype=cp.complex128)
        for g in range(self.n_gpus):
            start = g * self.sub_sv_size
            if g == 0:
                full[start:start + self.sub_sv_size] = self.sub_svs[g]
            else:
                # P2P copy from GPU g to GPU 0
                with cp.cuda.Device(g):
                    src = self.sub_svs[g]
                cp.cuda.Device(0).use()
                full[start:start + self.sub_sv_size] = cp.asarray(
                    cp.asnumpy(src))  # safe fallback; use P2P if available
        return full

    @state.setter
    def state(self, value):
        """Allow sim.state[:] = 0 etc. by distributing."""
        if isinstance(value, (int, float, complex)):
            for g in range(self.n_gpus):
                cp.cuda.Device(g).use()
                self.sub_svs[g][:] = value
        else:
            self.set_state(cp.asnumpy(value) if hasattr(value, 'get')
                           else np.asarray(value))

    def get_probabilities(self):
        self.restore_permutation()
        full = np.empty(self.n_states, dtype=np.float64)
        for g in range(self.n_gpus):
            cp.cuda.Device(g).use()
            start = g * self.sub_sv_size
            full[start:start + self.sub_sv_size] = cp.asnumpy(
                cp.abs(self.sub_svs[g]) ** 2)
        return full


def initialize_state_factored_multigpu(sim, params, ancilla_qubit,
                                       start_on_upper=True,
                                       ancilla_gate=None):
    """
    Factored GPU-native initialization for multi-GPU.

    Each GPU fills only its local slice of the state vector.
    CPU cost: 8 KB.  Per-GPU cost: 0.5 MB buffer.

    With 4 GPUs and ancilla as bit n-1, x3_MSB as bit n-2:
      GPU 0: ancilla=0, x3_MSB=0 → zero (if start_on_upper)
      GPU 1: ancilla=0, x3_MSB=1 → zero
      GPU 2: ancilla=1, x3_MSB=0 → Gaussian, j3 ∈ [0, N3/2)
      GPU 3: ancilla=1, x3_MSB=1 → Gaussian, j3 ∈ [N3/2, N3)
    """
    sim.restore_permutation()

    Ns = params.grid_dims()
    dxs = params.spacings()
    sigmas = [params.sigma_x0, params.sigma_x1,
              params.sigma_x2, params.sigma_x3]
    inits = [params.x0_init, params.x1_init,
             params.x2_init, params.x3_init]
    N0, N1, N2, N3 = Ns

    # Build 1D Gaussians on CPU (8 KB)
    gs = []
    for i in range(4):
        x = (np.arange(Ns[i]) - Ns[i] / 2) * dxs[i]
        gi = np.exp(-((x - inits[i]) ** 2) / (2 * sigmas[i] ** 2))
        gs.append(gi)
    norms = [np.linalg.norm(g) for g in gs]
    for i in range(4):
        gs[i] /= norms[i]

    n_global = sim.n_global_bits   # 2 for 4 GPUs
    n_local = sim.n_local_bits

    # Determine which GPUs get data
    # Global bits are [n_local, n_qubits) = [n_local, n_local+1, ...]
    # With standard qubit layout and identity permutation:
    #   bit (n_qubits - 1) = ancilla
    #   bit (n_qubits - 2) = MSB of x3
    # GPU g holds amplitudes where global bits = g
    # global_bit[0] = bit n_local (= n_qubits - 2 for 4 GPUs) → x3 MSB
    # global_bit[1] = bit n_local+1 (= n_qubits - 1) → ancilla
    # So GPU g = (ancilla_bit << 1) | x3_msb_bit ... but the bit ordering
    # depends on cuStateVec convention.
    #
    # Convention: GPU index g is formed by the global bits in order
    # [bit_{n_local}, bit_{n_local+1}, ...] as a binary number.
    # g = bit_{n_local} + 2 * bit_{n_local+1} + ...
    #
    # bit_{n_local}   = x3 MSB
    # bit_{n_local+1} = ancilla
    #
    # For start_on_upper=True (ancilla=1):
    #   ancilla=1 → bit_{n_local+1} = 1 → g has bit 1 set → g ∈ {2, 3}
    #   x3_MSB=0 → g = 2, x3_MSB=1 → g = 3

    if start_on_upper:
        ancilla_val = 1
    else:
        ancilla_val = 0

    # Zero all GPUs
    for g in range(sim.n_gpus):
        cp.cuda.Device(g).use()
        sim.sub_svs[g][:] = 0.0

    # For each GPU, determine if it contributes and which j3 range
    for g in range(sim.n_gpus):
        # Decode global bits
        # bit_{n_local+k} = (g >> k) & 1
        gpu_ancilla = (g >> (n_global - 1)) & 1  # highest global bit
        gpu_x3_msb = g & 1                        # lowest global bit

        if gpu_ancilla != ancilla_val:
            continue  # this GPU is the wrong surface → stays zero

        cp.cuda.Device(g).use()

        # g_gpu vectors on this device
        g_gpu = [cp.asarray(gs[i], dtype=cp.float64) for i in range(4)]

        # g01 = kron(g1, g0) in Fortran order (g0 fastest)
        g01 = cp.kron(g_gpu[1], g_gpu[0])

        # j3 range for this GPU
        j3_start = gpu_x3_msb * (N3 // 2)
        j3_end = j3_start + (N3 // 2)

        stride2 = N0 * N1
        stride3 = N0 * N1 * N2
        for j3 in range(j3_start, j3_end):
            c3 = g_gpu[3][j3]
            j3_local = j3 - j3_start
            for j2 in range(N2):
                c = c3 * g_gpu[2][j2]
                # Local offset: x3 MSB is NOT part of local address
                # Local address = j0 + N0*j1 + N0*N1*j2 + N0*N1*N2*j3_local
                local_off = j3_local * stride3 + j2 * stride2
                sim.sub_svs[g][local_off:local_off + stride2] = c * g01

        del g01, g_gpu
        cp.get_default_memory_pool().free_all_blocks()

    # Verify norm across all GPUs
    total_norm_sq = 0.0
    for g in range(sim.n_gpus):
        cp.cuda.Device(g).use()
        total_norm_sq += float(cp.sum(cp.abs(sim.sub_svs[g]) ** 2))
    total_norm = np.sqrt(total_norm_sq)

    if not np.isclose(total_norm, 1.0, rtol=1e-8):
        print(f"  Warning: renormalising (norm was {total_norm:.10f})")
        for g in range(sim.n_gpus):
            cp.cuda.Device(g).use()
            sim.sub_svs[g] /= total_norm

    # Apply ancilla gate if provided
    if ancilla_gate is not None:
        ancilla_gate(sim, ancilla_qubit)

    surface_label = "S₂ (upper)" if start_on_upper else "S₁ (lower)"
    print(f"  Initialised state on {surface_label} "
          f"(factored, multi-GPU, {sim.n_gpus} devices)")


# ═════════════════════════════════════════════════════════════════════════════
#  DISTRIBUTED AUTOCORRELATION TRACKER
# ═════════════════════════════════════════════════════════════════════════════

class AutocorrelationTrackerMultiGPU:

    def __init__(self, sim, params, start_on_upper=True):
        self.sim = sim
        self.params = params
        self.start_on_upper = start_on_upper
        self.n_spatial_states = params.n_spatial_states
        self.Ns = params.grid_dims()
        self._freed = False

        N0, N1, N2, N3 = self.Ns
        n_global = sim.n_global_bits

        # Identify which GPUs hold the active surface
        ancilla_val = 1 if start_on_upper else 0
        self.active_gpus = []
        self.gpu_j3_ranges = {}

        for g in range(sim.n_gpus):
            gpu_ancilla = (g >> (n_global - 1)) & 1
            gpu_x3_msb = g & 1
            if gpu_ancilla == ancilla_val:
                j3_start = gpu_x3_msb * (N3 // 2)
                j3_end = j3_start + (N3 // 2)
                self.active_gpus.append(g)
                self.gpu_j3_ranges[g] = (j3_start, j3_end)

        # Build g vectors on each active GPU
        dxs = params.spacings()
        sigmas = [params.sigma_x0, params.sigma_x1,
                  params.sigma_x2, params.sigma_x3]
        inits = [params.x0_init, params.x1_init,
                 params.x2_init, params.x3_init]

        self.g_per_gpu = {}
        for g in self.active_gpus:
            cp.cuda.Device(g).use()
            vecs = []
            for i in range(4):
                x = (np.arange(self.Ns[i]) - self.Ns[i] / 2) * dxs[i]
                gi = np.exp(-((x - inits[i]) ** 2) / (2 * sigmas[i] ** 2))
                gi /= np.linalg.norm(gi)
                vecs.append(cp.asarray(gi, dtype=cp.float64))
            self.g_per_gpu[g] = vecs

        # Sanity check
        c0 = self._compute()
        norm_err = abs(abs(c0) - 1.0)
        if norm_err > 1e-6:
            warnings.warn(
                f"AutocorrelationTrackerMultiGPU: |C(0)| - 1 = {norm_err:.2e}")
        print(f"  AutocorrelationTracker (multi-GPU): "
              f"active GPUs {self.active_gpus}")
        print(f"  C(0) = {c0:.8f}  (|C(0)| - 1 = {norm_err:.2e})")

    def _contract_gpu(self, g):
        """Contract ⟨ψ₀|ψ(t)⟩ on GPU g with zero extra memory."""
        cp.cuda.Device(g).use()
        vecs = self.g_per_gpu[g]
        state = self.sim.sub_svs[g] if hasattr(self.sim, 'sub_svs') else self.sim.state
    
        N0, N1, N2, N3 = [len(vecs[i]) for i in range(4)]
        stride2 = N0 * N1
        stride3 = stride2 * N2
        n_sp = stride3 * N3
    
        g01_conj = cp.kron(vecs[1], vecs[0])
    
        state_len = state.shape[0]
    
        if state_len >= 2 * n_sp:
            # Single GPU: state holds both surfaces
            offset = n_sp if self.start_on_upper else 0
            j3_start, j3_end = 0, N3
        else:
            # Multi-GPU: this GPU holds a j3 subset, no surface offset
            offset = 0
            n_local_j3 = state_len // stride3
            gpu_rank = self.active_gpus.index(g)
            j3_start = gpu_rank * n_local_j3
            j3_end = j3_start + n_local_j3
    
        total = cp.complex128(0.0)
        for j3_global in range(j3_start, j3_end):
            c3 = vecs[3][j3_global]
            j3_local = j3_global - j3_start
            for j2 in range(N2):
                c32 = c3 * vecs[2][j2]
                start = offset + j3_local * stride3 + j2 * stride2
                chunk = state[start:start + stride2]
                total += c32 * cp.dot(g01_conj, chunk)
    
        del g01_conj
        return complex(total)

    def _compute(self):
        """Sum contractions across active GPUs."""
        self.sim.restore_permutation()
        total = 0j
        for g in self.active_gpus:
            total += self._contract_gpu(g)
        return total

    def compute(self, sim=None):
        """Return autocorrelation dict compatible with BatchedDataRecorder4D."""
        if self._freed:
            raise RuntimeError("AutocorrelationTrackerMultiGPU: already freed")

        c_active = self._compute()

        if self.start_on_upper:
            return {'C_total': c_active, 'C_S1': 0j, 'C_S2': c_active}
        else:
            return {'C_total': c_active, 'C_S1': c_active, 'C_S2': 0j}

    def cleanup(self):
        if not self._freed:
            for g in self.active_gpus:
                cp.cuda.Device(g).use()
                del self.g_per_gpu[g]
                cp.get_default_memory_pool().free_all_blocks()
            self._freed = True

    def __del__(self):
        self.cleanup()

import numpy as np
import warnings

try:
    import cupy as cp
except ImportError:
    cp = None


# ═════════════════════════════════════════════════════════════════════════════
#  SINGLE-GPU VERSION
# ═════════════════════════════════════════════════════════════════════════════

class CrossCorrelationTracker:
    def __init__(self, sim, params, start_on_upper: bool = True):
        self.n_states = sim.n_states
        self.n_spatial_states = params.n_spatial_states
        self.Ns = params.grid_dims()                       # [N0, N1, N2, N3]
        self.start_on_upper = start_on_upper
        self._freed = False

        # ── Build factored g vectors on GPU ──
        dxs = params.spacings()
        sigmas = [params.sigma_x0, params.sigma_x1,
                  params.sigma_x2, params.sigma_x3]
        inits = [params.x0_init, params.x1_init,
                 params.x2_init, params.x3_init]

        self.g_gpu = []
        for i in range(4):
            x = (np.arange(self.Ns[i]) - self.Ns[i] / 2) * dxs[i]
            gi = np.exp(-((x - inits[i]) ** 2) / (2 * sigmas[i] ** 2))
            gi /= np.linalg.norm(gi)
            self.g_gpu.append(cp.asarray(gi, dtype=cp.float64))

        # ── Sanity check: the *active* surface should give |C(0)| ≈ 1 ──
        c0 = self._contract_both(sim)
        C_active = c0['C_S2'] if start_on_upper else c0['C_S1']
        norm_err = abs(abs(C_active) - 1.0)
        if norm_err > 1e-6:
            warnings.warn(
                f"CrossCorrelationTracker: |C_active(0)| - 1 = {norm_err:.2e}")

        mem_bytes = sum(g.nbytes for g in self.g_gpu)
        print(f"  CrossCorrelationTracker (factored): 4 vectors, "
              f"{mem_bytes / 1024:.1f} KB GPU  "
              f"(vs {self.n_states * 16 / 1e9:.1f} GB brute-force)")
        print(f"  C_S1(0) = {c0['C_S1']:.8f},  "
              f"C_S2(0) = {c0['C_S2']:.8f}")

    # ── Core contraction: ⟨g|block⟩ for one surface block ──

    def _contract_block(self, block_gpu) -> complex:
        """Contract a spatial block with the factored Gaussian → scalar."""
        N0, N1, N2, N3 = self.Ns
        psi_4d = block_gpu.reshape((N0, N1, N2, N3), order='F')

        t3 = cp.tensordot(psi_4d, self.g_gpu[3], axes=([3], [0]))
        t2 = cp.tensordot(t3, self.g_gpu[2], axes=([2], [0]))
        del t3
        t1 = cp.tensordot(t2, self.g_gpu[1], axes=([1], [0]))
        del t2
        c = cp.dot(self.g_gpu[0], t1)
        del t1
        cp.get_default_memory_pool().free_all_blocks()
        return complex(c)

    def _contract_both(self, sim) -> dict:
        """Contract g with both surface blocks."""
        n_sp = self.n_spatial_states
        C_S1 = self._contract_block(sim.state[:n_sp])
        C_S2 = self._contract_block(sim.state[n_sp:2 * n_sp])
        return {'C_total': C_S1 + C_S2, 'C_S1': C_S1, 'C_S2': C_S2}

    @property
    def active_gpus(self):
        """Compatibility with AutocorrelationTrackerMultiGPU interface."""
        return self.s1_gpus + self.s2_gpus

    # ── Public API (drop-in for AutocorrelationTracker.compute) ──

    def compute(self, sim) -> dict:
        """
        Returns:
            {'C_total': C_S1 + C_S2,
             'C_S1':    ⟨g|ψ_S₁(t)⟩,
             'C_S2':    ⟨g|ψ_S₂(t)⟩}
        """
        if self._freed:
            raise RuntimeError("CrossCorrelationTracker: already freed")
        return self._contract_both(sim)

    def cleanup(self):
        if not self._freed:
            del self.g_gpu
            self._freed = True
            cp.get_default_memory_pool().free_all_blocks()

    def __del__(self):
        self.cleanup()


# ═════════════════════════════════════════════════════════════════════════════
#  MULTI-GPU VERSION
# ═════════════════════════════════════════════════════════════════════════════

class CrossCorrelationTrackerMultiGPU:
    def __init__(self, sim, params, start_on_upper: bool = True):
        self.sim = sim
        self.params = params
        self.start_on_upper = start_on_upper
        self.n_spatial_states = params.n_spatial_states
        self.Ns = params.grid_dims()
        self._freed = False

        N0, N1, N2, N3 = self.Ns
        n_global = sim.n_global_bits

        # ── Map every GPU to its surface and j3 range ──
        # GPU index bit layout (4 GPUs, 2 global bits):
        #   bit 0 (lowest)  = x3 MSB
        #   bit 1 (highest) = ancilla
        # ancilla=0 → S₁,  ancilla=1 → S₂
        self.s1_gpus = []          # GPUs holding S₁ block
        self.s2_gpus = []          # GPUs holding S₂ block
        self.gpu_j3_ranges = {}    # g → (j3_start, j3_end)

        for g in range(sim.n_gpus):
            gpu_ancilla = (g >> (n_global - 1)) & 1
            gpu_x3_msb = g & 1
            j3_start = gpu_x3_msb * (N3 // 2)
            j3_end = j3_start + (N3 // 2)
            self.gpu_j3_ranges[g] = (j3_start, j3_end)

            if gpu_ancilla == 0:
                self.s1_gpus.append(g)
            else:
                self.s2_gpus.append(g)

        # ── Replicate g vectors on every GPU ──
        dxs = params.spacings()
        sigmas = [params.sigma_x0, params.sigma_x1,
                  params.sigma_x2, params.sigma_x3]
        inits = [params.x0_init, params.x1_init,
                 params.x2_init, params.x3_init]

        self.g_per_gpu = {}
        for g in range(sim.n_gpus):
            cp.cuda.Device(g).use()
            vecs = []
            for i in range(4):
                x = (np.arange(self.Ns[i]) - self.Ns[i] / 2) * dxs[i]
                gi = np.exp(-((x - inits[i]) ** 2) / (2 * sigmas[i] ** 2))
                gi /= np.linalg.norm(gi)
                vecs.append(cp.asarray(gi, dtype=cp.float64))
            self.g_per_gpu[g] = vecs

        # ── Sanity check ──
        c0 = self._compute_both()
        C_active = c0['C_S2'] if start_on_upper else c0['C_S1']
        norm_err = abs(abs(C_active) - 1.0)
        if norm_err > 1e-6:
            warnings.warn(
                f"CrossCorrelationTrackerMultiGPU: "
                f"|C_active(0)| - 1 = {norm_err:.2e}")

        print(f"  CrossCorrelationTracker (multi-GPU): "
              f"S₁ GPUs {self.s1_gpus}, S₂ GPUs {self.s2_gpus}")
        print(f"  C_S1(0) = {c0['C_S1']:.8f},  "
              f"C_S2(0) = {c0['C_S2']:.8f}")

    # ── Per-GPU contraction (identical algorithm to AutocorrelationTracker) ──

    def _contract_gpu(self, g) -> complex:
        """Contract ⟨g|chunk⟩ on GPU g."""
        cp.cuda.Device(g).use()
        vecs = self.g_per_gpu[g]
        state = self.sim.sub_svs[g]

        N0, N1, N2 = self.Ns[0], self.Ns[1], self.Ns[2]
        stride2 = N0 * N1
        stride3 = stride2 * N2

        g01_conj = cp.kron(vecs[1], vecs[0])     # Fortran order

        j3_start, j3_end = self.gpu_j3_ranges[g]

        total = cp.complex128(0.0)
        for j3_global in range(j3_start, j3_end):
            c3 = vecs[3][j3_global]
            j3_local = j3_global - j3_start
            for j2 in range(N2):
                c32 = c3 * vecs[2][j2]
                start = j3_local * stride3 + j2 * stride2
                chunk = state[start:start + stride2]
                total += c32 * cp.dot(g01_conj, chunk)

        del g01_conj
        cp.get_default_memory_pool().free_all_blocks()
        return complex(total)

    def _contract_surface(self, gpu_list) -> complex:
        """Sum contractions across a set of GPUs (one surface)."""
        total = 0j
        for g in gpu_list:
            total += self._contract_gpu(g)
        return total

    @property
    def active_gpus(self):
        """Compatibility with AutocorrelationTrackerMultiGPU interface."""
        return self.s1_gpus + self.s2_gpus

    def _compute_both(self) -> dict:
        """Contract g with both surfaces."""
        self.sim.restore_permutation()
        C_S1 = self._contract_surface(self.s1_gpus)
        C_S2 = self._contract_surface(self.s2_gpus)
        return {'C_total': C_S1 + C_S2, 'C_S1': C_S1, 'C_S2': C_S2}

    # ── Public API ──

    def compute(self, sim=None) -> dict:
        """
        Drop-in replacement for AutocorrelationTrackerMultiGPU.compute().

        Returns:
            {'C_total': C_S1 + C_S2,
             'C_S1':    ⟨g|ψ_S₁(t)⟩,
             'C_S2':    ⟨g|ψ_S₂(t)⟩}
        """
        if self._freed:
            raise RuntimeError(
                "CrossCorrelationTrackerMultiGPU: already freed")
        return self._compute_both()

    def cleanup(self):
        if not self._freed:
            for g in range(self.sim.n_gpus):
                cp.cuda.Device(g).use()
                if g in self.g_per_gpu:
                    del self.g_per_gpu[g]
                cp.get_default_memory_pool().free_all_blocks()
            self._freed = True

    def __del__(self):
        self.cleanup()


# ═════════════════════════════════════════════════════════════════════════════
#  DISTRIBUTED OBSERVABLES
# ═════════════════════════════════════════════════════════════════════════════

_abs2_kernels = {}  # per-device lazy cache


def _get_abs2_kernel(device_id):
    if device_id not in _abs2_kernels:
        cp.cuda.Device(device_id).use()
        _abs2_kernels[device_id] = cp.ElementwiseKernel(
            'complex128 z', 'float64 out',
            'double r = z.real(), im = z.imag(); out = r*r + im*im;',
            'abs2_multigpu')
    return _abs2_kernels[device_id]

_norm2_kernel = cp.ReductionKernel(
    'complex128 x',        # input
    'float64 y',           # output
    'x.real()*x.real() + x.imag()*x.imag()',  # map
    'a + b',               # reduce
    'y = a',               # post
    '0',                   # identity
    'norm2_kernel'
)

def compute_all_observables_multigpu(sim, params):
    """Distributed observables — zero temp memory."""
    sim.restore_permutation()          # ← ADD THIS LINE
    P0, P1 = 0.0, 0.0
    for g in range(sim.n_gpus):
        cp.cuda.Device(g).use()
        prob_g = float(_norm2_kernel(sim.sub_svs[g]))
        ancilla_val = (g >> (sim.n_global_bits - 1)) & 1
        if ancilla_val == 0:
            P0 += prob_g
        else:
            P1 += prob_g
    return P0, P1, {}, {}