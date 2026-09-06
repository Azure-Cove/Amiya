"""定时检查与任务调度（骨架）。

如果以后需要"每天 8 点"这类固定时刻任务，放在这里维护一个待执行列表，
由 engine 在每轮检查时调用 due_tasks() 取出到点的任务。
目前 engine 只用固定间隔轮询，这个文件先留空。
"""


class Scheduler:

    def due_tasks(self) -> list[str]:
        raise NotImplementedError
