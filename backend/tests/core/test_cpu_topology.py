"""Physical cores in the process affinity (core/cpu_topology)."""

from ocabra.core import cpu_topology


def test_counts_physical_cores_of_the_affinity(monkeypatch, tmp_path):
    # 4 logical CPUs, two per core: cpu0/cpu2 share core 0, cpu1/cpu3 core 1.
    for cpu, core in ((0, 0), (1, 1), (2, 0), (3, 1)):
        topo = tmp_path / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        (topo / "physical_package_id").write_text("0\n")
        (topo / "core_id").write_text(f"{core}\n")
    monkeypatch.setattr(cpu_topology, "_SYS_CPU", tmp_path)
    monkeypatch.setattr(cpu_topology.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    cpu_topology.available_physical_cores.cache_clear()
    assert cpu_topology.available_physical_cores() == 2
    monkeypatch.setattr(cpu_topology.os, "sched_getaffinity", lambda pid: {0, 2})
    cpu_topology.available_physical_cores.cache_clear()
    assert cpu_topology.available_physical_cores() == 1
    cpu_topology.available_physical_cores.cache_clear()
