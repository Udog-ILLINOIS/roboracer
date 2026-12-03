"""Unit tests for perception/localizer_blocks.py (no ROS needed): python3 -m pytest ws/src/perception/test/test_localizer_blocks.py"""
from pathlib import Path

import pytest

from perception.localizer_blocks import LOCALIZERS, resolve

PERCEPTION = Path(__file__).resolve().parents[1]   # ws/src/perception


def test_default_is_cartographer():
    assert resolve('cartographer') is LOCALIZERS['cartographer']


def test_unknown_localizer_is_an_error():
    with pytest.raises(ValueError, match='localizer must be one of cartographer, mcl'):
        resolve('kld')


# the file where each localizer loads its map, and the node that publishes its pose
LOADS_MAP = {'cartographer': 'launch/localization.launch.py', 'mcl': 'perception/mcl_node.py'}


@pytest.mark.parametrize('localizer', list(LOCALIZERS.values()), ids=lambda l: l.name)
def test_localizer_loads_the_map_it_declares(localizer):
    assert localizer.map_file in (PERCEPTION / LOADS_MAP[localizer.name]).read_text()


@pytest.mark.parametrize('localizer,node', [('cartographer', 'localization_gate.py'), ('mcl', 'mcl_node.py')])
def test_localizer_publishes_the_contract_topic(localizer, node):
    # the contract: /localized_pose from the node that the launch file starts
    assert '/localized_pose' in (PERCEPTION / 'perception' / node).read_text()
    assert localizer in LOCALIZERS


def test_both_localizers_take_the_race_arguments():
    for localizer in LOCALIZERS.values():
        assert set(localizer.args) == {'track', 'use_sim_time'}
