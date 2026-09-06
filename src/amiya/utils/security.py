"""安全相关的纯函数：路径边界、私有网络判断、密钥脱敏。

这是沙箱的内核。工具函数在碰文件或网络之前先经过这里；
分发器会把 SandboxViolation 变成一段文字还给模型，不会中断对话。
不依赖项目其他模块，方便单独测试（tests/test_security.py）。
"""

import ipaddress
import socket
from pathlib import Path


class SandboxViolation(Exception):
    """工具试图越过沙箱边界（路径逃出工作目录、访问私有网络等）。"""


def resolve_inside(path: str | Path, root: Path) -> Path:
    """把 path 解析成绝对真实路径，并确认它在 root 之内，否则抛 SandboxViolation。

    相对路径相对于 root。".."、绝对路径、另一个盘符、符号链接都在 resolve() 之后统一判断，
    所以无论怎么写都逃不出去。root 自身也算"在内"。
    """
    root = root.resolve()
    target = Path(path)
    if not target.is_absolute():
        target = root / target
    target = target.resolve()
    if not target.is_relative_to(root):
        raise SandboxViolation(f"路径 {path} 不在工作目录之内")
    return target


def is_private_host(host: str) -> bool:
    """host（域名或 IP）是否指向本机或私有网段。

    域名先解析成 IP 再判断，解析结果里只要有一个是私有地址就算私有；解析失败也算私有，宁可拒绝。
    用途：网络工具拒绝访问 127.0.0.1、192.168.x.x 这类地址，防止网页内容诱导模型去碰局域网里的服务。
    """
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError):
        return True
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            return True
    return False


def mask_secret(secret: str) -> str:
    """把密钥打码后用于日志，例如 sk-abc...xyz。"""
    if len(secret) <= 8:
        return "***"
    return f"{secret[:6]}...{secret[-3:]}"
