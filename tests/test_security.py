"""沙箱内核的测试：这些用例就是攻击用例，任何一条失败都意味着门松了。"""

import pytest
from dotenv import dotenv_values

from amiya.config import PROJECT_ROOT
from amiya.utils.security import SandboxViolation, is_private_host, mask_secret, resolve_inside


def test_resolve_inside_accepts_paths_within_root(tmp_path):
    (tmp_path / "a").mkdir()
    assert resolve_inside("a/b.txt", tmp_path) == (tmp_path / "a" / "b.txt").resolve()
    assert resolve_inside("a/../c.txt", tmp_path) == (tmp_path / "c.txt").resolve()   # 绕一圈但没出去
    assert resolve_inside(".", tmp_path) == tmp_path.resolve()                          # 根目录本身
    assert resolve_inside(tmp_path / "a", tmp_path) == (tmp_path / "a").resolve()       # 根内的绝对路径


def test_resolve_inside_rejects_escapes(tmp_path):
    with pytest.raises(SandboxViolation):
        resolve_inside("../outside.txt", tmp_path)
    with pytest.raises(SandboxViolation):
        resolve_inside("a/../../outside.txt", tmp_path)
    with pytest.raises(SandboxViolation):
        resolve_inside(tmp_path.parent / "sibling.txt", tmp_path)          # 根外的绝对路径
    with pytest.raises(SandboxViolation):
        resolve_inside(str(tmp_path) + "_evil/x.txt", tmp_path)             # 前缀相同但不是子目录


def test_is_private_host():
    for host in ["127.0.0.1", "localhost", "0.0.0.0", "192.168.1.99", "10.0.0.1", "172.16.5.5", "::1", "169.254.1.1"]:
        assert is_private_host(host), host
    for host in ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111"]:
        assert not is_private_host(host), host
    assert is_private_host("this-domain-does-not-exist.invalid")   # 解析失败当作私有，宁可拒绝


def test_mask_secret():
    assert mask_secret("sk-abcdefghijklmnop") == "sk-abc...nop"
    assert mask_secret("short") == "***"


def test_env_example_contains_no_credentials():
    """公开模板只保留变量名，失败时不要把值写进测试日志。"""
    template = dotenv_values(PROJECT_ROOT / ".env.example", interpolate=False)
    assert {"SILICONFLOW_API_KEY", "AMIYA_API_TOKEN"} <= set(template)
    populated = [name for name, value in template.items() if value]
    assert not populated, f"请清空 .env.example 中的变量值：{populated}"
