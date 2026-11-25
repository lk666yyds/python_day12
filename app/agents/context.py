from dataclasses import dataclass

# @dataclass 是 Python 标准库 dataclasses 提供的装饰器,作用是自动生成常用的魔术方法
# frozen=True 表示创建不可变（冻结）的数据类
# - 表示 Context 创建后不能修改，符合运行时上下文只提供外部信息、不保存任务中间状态的定位
@dataclass(frozen=True)
class InsuranceAgentContext:
    """保险顾问Agent运行时上下文"""
    user_id: int