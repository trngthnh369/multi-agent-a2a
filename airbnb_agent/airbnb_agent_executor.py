from typing import Any, Optional, Dict, List
import logging
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
import time
import uuid

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.types import (
    TaskArtifactUpdateEvent,
    TaskStatusUpdateEvent,
    TaskState,
    TaskStatus,
)
from a2a.utils import (
    new_agent_text_message,
    new_task,
    new_text_artifact,
)

from .airbnb_agent import AirbnbAgent, create_airbnb_agent

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ExecutionState(Enum):
    """Trạng thái thực thi của agent"""
    IDLE = "idle"
    STARTING = "starting"
    PROCESSING = "processing"
    WAITING_INPUT = "waiting_input"
    COMPLETING = "completing"
    COMPLETED = "completed"
    ERROR = "error"
    CANCELLED = "cancelled"

@dataclass
class ExecutionContext:
    """Context thông tin cho việc thực thi"""
    task_id: str
    context_id: str
    user_query: str
    start_time: float
    state: ExecutionState = ExecutionState.IDLE
    retry_count: int = 0
    error_message: Optional[str] = None
    
    @property
    def execution_duration(self) -> float:
        """Thời gian thực thi tính bằng giây"""
        return time.time() - self.start_time

class AirbnbAgentExecutor(AgentExecutor):
    """
    Executor chuyên xử lý các tác vụ Airbnb thông qua A2A Protocol
    
    Đóng vai trò cầu nối giữa A2A Server và AirbnbAgent,
    xử lý streaming responses và quản lý lifecycle của task
    """
    
    def __init__(
        self, 
        mcp_tools: List[Any], 
        model_name: Optional[str] = None,
        max_retry_attempts: int = 3,
        timeout_seconds: int = 300
    ):
        """
        Khởi tạo AirbnbAgentExecutor
        
        Args:
            mcp_tools: Danh sách MCP tools cho Airbnb operations
            model_name: Tên model Google GenAI (optional)
            max_retry_attempts: Số lần retry tối đa khi có lỗi
            timeout_seconds: Timeout cho việc thực thi task
        """
        super().__init__()
        
        try:
            self.agent = create_airbnb_agent(mcp_tools, model_name)
            logger.info(f"Initialized AirbnbAgent with {len(mcp_tools)} tools")
        except Exception as e:
            logger.error(f"Failed to initialize AirbnbAgent: {e}")
            raise
            
        self.max_retry_attempts = max_retry_attempts
        self.timeout_seconds = timeout_seconds
        
        # Tracking active executions
        self._active_executions: Dict[str, ExecutionContext] = {}
        self._execution_lock = asyncio.Lock()
        
        # Performance metrics
        self._metrics = {
            'total_executions': 0,
            'successful_executions': 0,
            'failed_executions': 0,
            'average_duration': 0.0,
            'last_execution_time': None
        }
    
    async def execute(
        self, 
        context: RequestContext, 
        event_queue: EventQueue
    ) -> None:
        """
        Xử lý tác vụ từ A2A Server với streaming response
        
        Args:
            context: RequestContext chứa thông tin request
            event_queue: EventQueue để gửi events về A2A Server
        """
        execution_context = None
        
        try:
            # Tạo execution context
            execution_context = await self._create_execution_context(context)
            
            # Validate đầu vào
            self._validate_request_context(context)
            
            # Lấy query từ user
            query = context.get_user_input()
            if not query or not query.strip():
                raise ValueError("Empty user query")
                
            logger.info(f"Starting execution for task {execution_context.task_id}: {query[:100]}...")
            
            # Tạo hoặc lấy task hiện tại
            task = await self._get_or_create_task(context, event_queue)
            
            # Cập nhật metrics
            await self._update_metrics('start')
            
            # Thực hiện streaming execution với timeout
            await asyncio.wait_for(
                self._execute_with_streaming(query, task.contextId, event_queue, execution_context),
                timeout=self.timeout_seconds
            )
            
            # Hoàn tất thành công
            execution_context.state = ExecutionState.COMPLETED
            await self._update_metrics('success')
            
            logger.info(f"Execution completed successfully for task {execution_context.task_id}")
            
        except asyncio.TimeoutError:
            logger.error(f"Execution timeout for task {execution_context.task_id if execution_context else 'unknown'}")
            await self._handle_execution_error(
                "Execution timeout - the task took too long to complete",
                event_queue,
                execution_context
            )
        except ValueError as e:
            logger.error(f"Validation error: {e}")
            await self._handle_execution_error(
                f"Invalid request: {str(e)}",
                event_queue,
                execution_context
            )
        except Exception as e:
            logger.error(f"Unexpected error in execution: {e}")
            await self._handle_execution_error(
                f"An unexpected error occurred: {str(e)}",
                event_queue,
                execution_context
            )
        finally:
            # Cleanup execution context
            if execution_context:
                await self._cleanup_execution_context(execution_context)
    
    async def _create_execution_context(self, context: RequestContext) -> ExecutionContext:
        """Tạo execution context cho việc tracking"""
        task_id = context.current_task.id if context.current_task else str(uuid.uuid4())
        context_id = context.contextId or str(uuid.uuid4())
        
        execution_context = ExecutionContext(
            task_id=task_id,
            context_id=context_id,
            user_query=context.get_user_input() or "",
            start_time=time.time(),
            state=ExecutionState.STARTING
        )
        
        async with self._execution_lock:
            self._active_executions[task_id] = execution_context
            
        return execution_context
    
    def _validate_request_context(self, context: RequestContext) -> None:
        """Validate request context"""
        if not context:
            raise ValueError("RequestContext cannot be None")
        if not hasattr(context, 'get_user_input'):
            raise ValueError("RequestContext missing get_user_input method")
    
    async def _get_or_create_task(self, context: RequestContext, event_queue: EventQueue):
        """Lấy task hiện tại hoặc tạo mới nếu chưa có"""
        task = context.current_task
        
        if not task:
            logger.debug("Creating new task")
            task = new_task(context.message)
            await event_queue.enqueue_event(task)
            logger.debug(f"Created and enqueued new task: {task.id}")
        else:
            logger.debug(f"Using existing task: {task.id}")
            
        return task
    
    async def _execute_with_streaming(
        self,
        query: str,
        context_id: str,
        event_queue: EventQueue,
        execution_context: ExecutionContext
    ) -> None:
        """
        Thực hiện streaming execution với xử lý từng chunk
        """
        execution_context.state = ExecutionState.PROCESSING
        chunk_count = 0
        
        try:
            async for event in self.agent.stream(query, context_id):
                chunk_count += 1
                logger.debug(f"Processing chunk {chunk_count} for task {execution_context.task_id}")
                
                # Xử lý event dựa trên trạng thái
                await self._process_stream_event(event, event_queue, execution_context)
                
                # Kiểm tra nếu task đã completed
                if event.get('is_task_complete', False):
                    execution_context.state = ExecutionState.COMPLETING
                    break
                    
                # Kiểm tra nếu cần input từ user
                if event.get('require_user_input', False):
                    execution_context.state = ExecutionState.WAITING_INPUT
                    
        except Exception as e:
            logger.error(f"Error during streaming execution: {e}")
            execution_context.error_message = str(e)
            execution_context.state = ExecutionState.ERROR
            raise
            
        logger.info(f"Processed {chunk_count} chunks for task {execution_context.task_id}")
    
    async def _process_stream_event(
        self,
        event: Dict[str, Any],
        event_queue: EventQueue,
        execution_context: ExecutionContext
    ) -> None:
        """
        Xử lý từng stream event và gửi appropriate A2A events
        """
        try:
            content = event.get('content', '')
            is_task_complete = event.get('is_task_complete', False)
            require_user_input = event.get('require_user_input', False)
            
            # Tạo agent message
            if content:
                message = new_agent_text_message(content, execution_context.task_id)
                
                # Tạo artifact nếu có nội dung
                artifact = new_text_artifact(content)
                artifact_event = TaskArtifactUpdateEvent(
                    artifact=artifact,
                    message=message
                )
                await event_queue.enqueue_event(artifact_event)
            
            # Xác định trạng thái task và gửi status update
            if is_task_complete:
                await self._send_completion_status(event_queue, execution_context)
            elif require_user_input:
                await self._send_input_required_status(event_queue, execution_context)
            else:
                await self._send_working_status(event_queue, execution_context)
                
        except Exception as e:
            logger.error(f"Error processing stream event: {e}")
            raise
    
    async def _send_completion_status(
        self,
        event_queue: EventQueue,
        execution_context: ExecutionContext
    ) -> None:
        """Gửi status completed về A2A Server"""
        status_event = TaskStatusUpdateEvent(
            status=TaskStatus(state=TaskState.completed),
            message=new_agent_text_message(
                "Task completed successfully", 
                execution_context.task_id
            )
        )
        await event_queue.enqueue_event(status_event)
        logger.debug(f"Sent completion status for task {execution_context.task_id}")
    
    async def _send_input_required_status(
        self,
        event_queue: EventQueue,
        execution_context: ExecutionContext
    ) -> None:
        """Gửi status input_required về A2A Server"""
        status_event = TaskStatusUpdateEvent(
            status=TaskStatus(state=TaskState.input_required),
            message=new_agent_text_message(
                "Additional input required from user",
                execution_context.task_id
            )
        )
        await event_queue.enqueue_event(status_event)
        logger.debug(f"Sent input_required status for task {execution_context.task_id}")
    
    async def _send_working_status(
        self,
        event_queue: EventQueue,
        execution_context: ExecutionContext
    ) -> None:
        """Gửi status working về A2A Server"""
        status_event = TaskStatusUpdateEvent(
            status=TaskStatus(state=TaskState.working),
            message=new_agent_text_message(
                "Processing your request...",
                execution_context.task_id
            )
        )
        await event_queue.enqueue_event(status_event)
    
    async def _handle_execution_error(
        self,
        error_message: str,
        event_queue: EventQueue,
        execution_context: Optional[ExecutionContext]
    ) -> None:
        """Xử lý lỗi và gửi error status về A2A Server"""
        try:
            if execution_context:
                execution_context.state = ExecutionState.ERROR
                execution_context.error_message = error_message
            
            # Gửi artifact với error message
            message = new_agent_text_message(
                error_message, 
                execution_context.task_id if execution_context else "unknown"
            )
            artifact = new_text_artifact(error_message)
            
            artifact_event = TaskArtifactUpdateEvent(
                artifact=artifact,
                message=message
            )
            await event_queue.enqueue_event(artifact_event)
            
            # Gửi status failed
            status_event = TaskStatusUpdateEvent(
                status=TaskStatus(state=TaskState.failed),
                message=message
            )
            await event_queue.enqueue_event(status_event)
            
            await self._update_metrics('error')
            
        except Exception as e:
            logger.error(f"Error handling execution error: {e}")
    
    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """
        Xử lý yêu cầu hủy task (hiện tại không hỗ trợ)
        
        Args:
            context: RequestContext
            event_queue: EventQueue
            
        Raises:
            Exception: Cancel operation not supported
        """
        task_id = context.current_task.id if context.current_task else "unknown"
        logger.warning(f"Cancel requested for task {task_id} - not supported")
        
        # Có thể implement graceful cancellation trong tương lai
        # Hiện tại chỉ raise exception theo spec
        
        try:
            # Gửi cancellation message trước khi raise exception
            error_message = "Task cancellation is not currently supported"
            message = new_agent_text_message(error_message, task_id)
            
            artifact = new_text_artifact(error_message)
            artifact_event = TaskArtifactUpdateEvent(
                artifact=artifact,
                message=message
            )
            await event_queue.enqueue_event(artifact_event)
            
            # Update execution context if exists
            async with self._execution_lock:
                if task_id in self._active_executions:
                    self._active_executions[task_id].state = ExecutionState.CANCELLED
            
        except Exception as e:
            logger.error(f"Error during cancel handling: {e}")
        
        raise Exception('cancel not supported')
    
    async def _cleanup_execution_context(self, execution_context: ExecutionContext) -> None:
        """Cleanup execution context sau khi hoàn tất"""
        async with self._execution_lock:
            if execution_context.task_id in self._active_executions:
                del self._active_executions[execution_context.task_id]
                logger.debug(f"Cleaned up execution context for task {execution_context.task_id}")
    
    async def _update_metrics(self, event_type: str) -> None:
        """Cập nhật performance metrics"""
        try:
            if event_type == 'start':
                self._metrics['total_executions'] += 1
                self._metrics['last_execution_time'] = time.time()
            elif event_type == 'success':
                self._metrics['successful_executions'] += 1
            elif event_type == 'error':
                self._metrics['failed_executions'] += 1
                
            # Tính average duration
            if self._metrics['total_executions'] > 0:
                success_rate = self._metrics['successful_executions'] / self._metrics['total_executions']
                logger.debug(f"Current success rate: {success_rate:.2%}")
                
        except Exception as e:
            logger.warning(f"Error updating metrics: {e}")
    
    def get_execution_stats(self) -> Dict[str, Any]:
        """Trả về thống kê thực thi"""
        active_count = len(self._active_executions)
        return {
            'active_executions': active_count,
            'total_executions': self._metrics['total_executions'],
            'successful_executions': self._metrics['successful_executions'],
            'failed_executions': self._metrics['failed_executions'],
            'success_rate': (
                self._metrics['successful_executions'] / self._metrics['total_executions']
                if self._metrics['total_executions'] > 0 else 0
            ),
            'last_execution_time': self._metrics['last_execution_time'],
            'agent_info': self.agent.get_agent_info()
        }
    
    def get_active_executions(self) -> List[Dict[str, Any]]:
        """Trả về danh sách active executions"""
        return [
            {
                'task_id': ctx.task_id,
                'context_id': ctx.context_id,
                'state': ctx.state.value,
                'duration': ctx.execution_duration,
                'retry_count': ctx.retry_count,
                'query_preview': ctx.user_query[:100] + "..." if len(ctx.user_query) > 100 else ctx.user_query
            }
            for ctx in self._active_executions.values()
        ]
    
    async def health_check(self) -> Dict[str, Any]:
        """Kiểm tra health của executor và agent"""
        try:
            # Kiểm tra agent health
            agent_health = await self.agent.health_check()
            
            # Kiểm tra executor state
            active_executions = len(self._active_executions)
            
            is_healthy = (
                agent_health.get('status') == 'healthy' and
                active_executions < 100  # Arbitrary limit
            )
            
            return {
                'status': 'healthy' if is_healthy else 'unhealthy',
                'executor': {
                    'active_executions': active_executions,
                    'total_executions': self._metrics['total_executions'],
                    'success_rate': (
                        self._metrics['successful_executions'] / self._metrics['total_executions']
                        if self._metrics['total_executions'] > 0 else 0
                    )
                },
                'agent': agent_health,
                'timestamp': time.time()
            }
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'timestamp': time.time()
            }
    
    @asynccontextmanager
    async def execution_context_manager(self, context: RequestContext):
        """Context manager để quản lý execution lifecycle"""
        execution_context = await self._create_execution_context(context)
        try:
            yield execution_context
        finally:
            await self._cleanup_execution_context(execution_context)

# Factory function
def create_airbnb_agent_executor(
    mcp_tools: List[Any],
    model_name: Optional[str] = None,
    **kwargs
) -> AirbnbAgentExecutor:
    """
    Factory function để tạo AirbnbAgentExecutor
    
    Args:
        mcp_tools: Danh sách MCP tools
        model_name: Tên model (optional)
        **kwargs: Additional configuration options
        
    Returns:
        Configured AirbnbAgentExecutor instance
    """
    return AirbnbAgentExecutor(
        mcp_tools=mcp_tools,
        model_name=model_name,
        **kwargs
    )

if __name__ == "__main__":
    # Example usage and testing
    async def test_executor():
        # Mock setup for testing
        mock_tools = []
        
        try:
            executor = create_airbnb_agent_executor(mock_tools)
            
            # Health check
            health = await executor.health_check()
            print(f"Executor health: {health}")
            
            # Stats
            stats = executor.get_execution_stats()
            print(f"Executor stats: {stats}")
            
        except Exception as e:
            print(f"Test failed: {e}")
    
    asyncio.run(test_executor())