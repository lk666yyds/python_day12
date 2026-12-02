from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app.core.exceptions import ApplicationError
from app.core.config import settings
from app.core.logging import configure_logging, get_logger
import uvicorn
from fastapi.responses import JSONResponse
from app.modules.product.router import router as product_router
from app.modules.chat_thread.router import router as chat_thread_router
import sys
# from app.agents.insurance_advisor import init_insurance_agent
from app.agents.orchestrator import init_insurance_orchestrator
from app.modules.chat.router import router as chat_router
from app.rag import close_rag  # 加载app.rag模块的时候就会自动创建pipeline对象和retriever
# 生命周期管理（预留）
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"【{settings.app.name}】应用启动中...")
    from app.infra.database import check_database, close_database
    from app.infra.checkpointer import init_checkpointer, close_checkpointer
    try:
        # 1.检查业务数据库连接
        await check_database()
        # 2.初始化checkpointer
        checkpointer = await init_checkpointer()
        # 3.初始化保险顾问Agent
        # app.state.agent = init_insurance_agent(checkpointer)
        #使用保险智能顾问的主graph处理用户请求
        app.state.agent = init_insurance_orchestrator(checkpointer=checkpointer)
        yield
    finally:
        logger.info("应用关闭中... ")
        await close_database()

        await close_checkpointer()
        # 关闭rag资源
        close_rag()
# 初始化日志系统
configure_logging(settings.logging.level)
logger = get_logger(__name__)

app = FastAPI(
    title=settings.app.name,
    debug=settings.app.debug,
    lifespan=lifespan,
)

# 注册路由
app.include_router(product_router)
app.include_router(chat_thread_router)
app.include_router(chat_router)

# CORS配置，解决跨域问题
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health", summary="健康检测接口")
async def health_check() -> dict[str, str]:
    logger.info("执行健康检查")
    return {"status": "ok"}

# 全局异常处理
@app.exception_handler(ApplicationError)
async def handle_application_error(request: Request, exc: ApplicationError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.code, "message": exc.message},
    )

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=False,
        loop= "asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto",
    )
