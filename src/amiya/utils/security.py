"""安全相关的小工具：脱敏、路径限制等。

TODO: 随着工具模块实现，补充以下内容
  - is_path_allowed(path, allowed_roots): 文件工具只能访问白名单目录
  - 高风险命令的黑名单
"""


def mask_secret(secret: str) -> str:
    """把密钥打码后用于日志，例如 sk-abc...xyz。"""
    if len(secret) <= 8:
        return "***"
    return f"{secret[:6]}...{secret[-3:]}"
