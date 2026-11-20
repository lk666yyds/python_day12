from tornado import options


class ApplicationError(Exception):
    """应用业务异常基类"""
    default_status_code:int=500
    default_code:str="APPLICATION_ERROR"
    default_message:str="服务器内部错误"

    def __init__(self,status_code:int|None=None,code:str|None=None,message:str|None=None):
        self.status_code=status_code or self.default_status_code
        self.code=code or self.default_code
        self.message=message or self.default_message