from dataclasses import replace

import numpy as np
import pytest

from counting.auto_trigger import AutoCounter, motion_ratio, scene_signature


class Clock:
    def __init__(self): self.now=100.0
    def __call__(self): return self.now
    def advance(self,seconds): self.now+=seconds


@pytest.fixture
def auto(cfg):
    clock=Clock()
    trigger=AutoCounter(None,None,replace(cfg,AUTO_STILL_SECONDS=3.0),clock)
    return trigger,clock


def still():
    return np.zeros((200,300,3),np.uint8)


def moved():
    frame=still(); frame[60:140,90:210]=255
    return frame


def test_motion_ratio(cfg):
    a,b=scene_signature(still(),cfg),scene_signature(moved(),cfg)
    assert motion_ratio(None,a,cfg.AUTO_PIXEL_THRESHOLD)==1.0
    assert motion_ratio(a,a,cfg.AUTO_PIXEL_THRESHOLD)==0.0
    assert motion_ratio(a,b,cfg.AUTO_PIXEL_THRESHOLD)>cfg.AUTO_MOTION_RATIO


def test_counts_once_after_still_period_then_waits_for_motion(auto):
    trigger,clock=auto
    assert not trigger.step(still())            # frame pertama hanya jadi pembanding
    clock.advance(2.9); assert not trigger.step(still())
    clock.advance(.2); assert trigger.step(still())
    trigger._finish(True)
    clock.advance(10); assert not trigger.step(still())
    assert trigger.status()["state"]=="waiting_motion"
    assert not trigger.step(moved())
    assert trigger.status()["state"]=="moving"
    clock.advance(3.1); assert trigger.step(moved())


def test_motion_restarts_still_timer(auto):
    trigger,clock=auto
    trigger.step(still())
    clock.advance(2); assert not trigger.step(moved())
    clock.advance(2); assert not trigger.step(moved())   # baru 2 detik sejak gerakan
    clock.advance(1.1); assert trigger.step(moved())


def test_failed_count_retries_after_another_still_period(auto):
    trigger,clock=auto
    trigger.step(still())
    clock.advance(3.1); assert trigger.step(still())
    trigger._finish(False,"gagal")
    assert trigger.status()["error"]=="gagal"
    clock.advance(1); assert not trigger.step(still())
    clock.advance(2.1); assert trigger.step(still())


def test_rearm_counts_same_arrangement_again(auto):
    trigger,clock=auto
    trigger.step(still())
    clock.advance(3.1); assert trigger.step(still())
    trigger._finish(True)
    trigger.rearm()
    assert not trigger.step(still())
    clock.advance(3.1); assert trigger.step(still())


def test_disabled_never_counts_until_enabled(auto):
    trigger,clock=auto
    assert trigger.set_enabled(False)["state"]=="off"
    trigger.step(still())
    clock.advance(10); assert not trigger.step(still())
    assert trigger.set_enabled(True)["enabled"]
    assert not trigger.step(still())
    clock.advance(3.1); assert trigger.step(still())
