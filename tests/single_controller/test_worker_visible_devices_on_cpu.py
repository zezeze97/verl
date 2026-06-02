from verl.single_controller.base.worker import _map_visible_device_to_local_rank


def test_map_visible_device_to_local_rank_for_physical_subset():
    assert _map_visible_device_to_local_rank("0", "0,1,2,4") == "0"
    assert _map_visible_device_to_local_rank("4", "0,1,2,4") == "3"


def test_map_visible_device_to_local_rank_leaves_local_ordinal_unchanged():
    assert _map_visible_device_to_local_rank("3", "0,1,2,4") == "3"
    assert _map_visible_device_to_local_rank("GPU-abcd", "GPU-1111,GPU-abcd") == "1"
    assert _map_visible_device_to_local_rank("2", None) == "2"

