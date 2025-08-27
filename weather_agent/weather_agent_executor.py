from typing import Any, Optional, Dict, List
import logging
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
import time
import uuid
import re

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

from .weather_agent import WeatherAgent, create_weather_agent

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ExecutionState(Enum):
    """Trạng thái thực thi của weather agent"""
    IDLE = "idle"
    STARTING = "starting"
    PROCESSING = "processing"
    FETCHING_WEATHER = "fetching_weather"
    WAITING_INPUT = "waiting_input"
    COMPLETING = "completing"
    COMPLETED = "completed"
    ERROR = "error"
    CANCELLED = "cancelled"

@dataclass
class WeatherExecutionContext:
    """Context thông tin cho việc thực thi weather queries"""
    task_id: str
    context_id: str
    user_query: str
    start_time: float
    state: ExecutionState = ExecutionState.IDLE
    retry_count: int = 0
    error_message: Optional[str] = None
    location_detected: Optional[str] = None
    weather_data_requested: bool = False
    
    @property
    def execution_duration(self) -> float:
        """Thời gian thực thi tính bằng giây"""
        return time.time() - self.start_time

class WeatherAgentExecutor(AgentExecutor):
    """
    Executor chuyên xử lý các tác vụ weather thông qua A2A Protocol
    
    Đóng vai trò cầu nối giữa A2A Server và WeatherAgent,
    xử lý streaming responses và quản lý lifecycle của weather tasks
    """
    
    def __init__(
        self, 
        mcp_tools: List[Any], 
        model_name: Optional[str] = None,
        max_retry_attempts: int = 3,
        timeout_seconds: int = 180  # Weather queries thường nhanh hơn Airbnb
    ):
        """
        Khởi tạo WeatherAgentExecutor
        
        Args:
            mcp_tools: Danh sách MCP tools cho weather operations
            model_name: Tên model Google GenAI (optional, default: gemini-2.0-flash-exp)
            max_retry_attempts: Số lần retry tối đa khi có lỗi
            timeout_seconds: Timeout cho việc thực thi weather task
        """
        super().__init__()
        
        try:
            self.agent = create_weather_agent(mcp_tools, model_name)
            logger.info(f"Initialized WeatherAgent with {len(mcp_tools)} tools")
        except Exception as e:
            logger.error(f"Failed to initialize WeatherAgent: {e}")
            raise
            
        self.max_retry_attempts = max_retry_attempts
        self.timeout_seconds = timeout_seconds
        
        # Tracking active weather executions
        self._active_executions: Dict[str, WeatherExecutionContext] = {}
        self._execution_lock = asyncio.Lock()
        
        # Weather-specific performance metrics
        self._metrics = {
            'total_weather_queries': 0,
            'successful_queries': 0,
            'failed_queries': 0,
            'location_detection_rate': 0.0,
            'average_response_time': 0.0,
            'weather_data_fetches': 0,
            'last_query_time': None
        }
        
        # Weather query patterns for analysis
        self.weather_patterns = [
            r'\b(weather|temperature|temp|forecast|rain|snow|sunny|cloudy)\b',
            r'\b(today|tomorrow|this week|weekend)\b',
            r'\b(hot|cold|warm|cool|humid|dry)\b',
            r'\b(storm|hurricane|tornado|blizzard)\b'
        ]
    
    async def execute(
        self, 
        context: RequestContext, 
        event_queue: EventQueue
    ) -> None:
        """
        Xử lý tác vụ weather từ A2A Server với streaming response
        
        Args:
            context: RequestContext chứa thông tin weather request
            event_queue: EventQueue để gửi events về A2A Server
        """
        execution_context = None
        
        try:
            # Tạo weather execution context
            execution_context = await self._create_weather_execution_context(context)
            
            # Validate đầu vào
            self._validate_weather_request_context(context)
            
            # Lấy query từ user và analyze
            query = context.get_user_input()
            if not query or not query.strip():
                raise ValueError("Empty weather query")
                
            # Analyze weather query
            self._analyze_weather_query(query, execution_context)
                
            logger.info(f"Starting weather execution for task {execution_context.task_id}: {query[:100]}...")
            
            # Tạo hoặc lấy task hiện tại
            task = await self._get_or_create_task(context, event_queue)
            
            # Cập nhật metrics
            await self._update_weather_metrics('start')
            
            # Thực hiện streaming execution với timeout
            await asyncio.wait_for(
                self._execute_weather_with_streaming(query, task.contextId, event_queue, execution_context),
                timeout=self.timeout_seconds
            )
            
            # Hoàn tất thành công
            execution_context.state = ExecutionState.COMPLETED
            await self._update_weather_metrics('success')
            
            logger.info(f"Weather execution completed successfully for task {execution_context.task_id}")
            
        except asyncio.TimeoutError:
            logger.error(f"Weather execution timeout for task {execution_context.task_id if execution_context else 'unknown'}")
            await self._handle_weather_execution_error(
                "Weather request timeout - please try again with a more specific location",
                event_queue,
                execution_context
            )
        except ValueError as e:
            logger.error(f"Weather validation error: {e}")
            await self._handle_weather_execution_error(
                f"Invalid weather request: {str(e)}",
                event_queue,
                execution_context
            )
        except Exception as e:
            logger.error(f"Unexpected error in weather execution: {e}")
            await self._handle_weather_execution_error(
                f"Weather service error: {str(e)}",
                event_queue,
                execution_context
            )
        finally:
            # Cleanup execution context
            if execution_context:
                await self._cleanup_weather_execution_context(execution_context)
    
    async def _create_weather_execution_context(self, context: RequestContext) -> WeatherExecutionContext:
        """Tạo weather execution context cho việc tracking"""
        task_id = context.current_task.id if context.current_task else str(uuid.uuid4())
        context_id = context.contextId or str(uuid.uuid4())
        
        execution_context = WeatherExecutionContext(
            task_id=task_id,
            context_id=context_id,
            user_query=context.get_user_input() or "",
            start_time=time.time(),
            state=ExecutionState.STARTING
        )
        
        async with self._execution_lock:
            self._active_executions[task_id] = execution_context
            
        return execution_context
    
    def _validate_weather_request_context(self, context: RequestContext) -> None:
        """Validate weather request context"""
        if not context:
            raise ValueError("RequestContext cannot be None")
        if not hasattr(context, 'get_user_input'):
            raise ValueError("RequestContext missing get_user_input method")
    
    def _analyze_weather_query(self, query: str, execution_context: WeatherExecutionContext) -> None:
        """Phân tích weather query để extract thông tin"""
        query_lower = query.lower()
        
        # Detect weather-related intent
        weather_score = sum(
            1 for pattern in self.weather_patterns 
            if re.search(pattern, query_lower, re.IGNORECASE)
        )
        
        execution_context.weather_data_requested = weather_score > 0
        
        # Try to detect location mentions
        # Patterns for US cities/states
        location_patterns = [
            r'\bin\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', # "in New York"
            r'\bat\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', # "at Chicago"  
            r'\bfor\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', # "for Miami"
        ]
        
        for pattern in location_patterns:
            match = re.search(pattern, query)
            if match:
                execution_context.location_detected = match.group(1)
                break
        
        logger.debug(f"Weather query analysis - Location: {execution_context.location_detected}, Weather intent: {execution_context.weather_data_requested}")
    
    async def _get_or_create_task(self, context: RequestContext, event_queue: EventQueue):
        """Lấy task hiện tại hoặc tạo mới nếu chưa có"""
        task = context.current_task
        
        if not task:
            logger.debug("Creating new weather task")
            task = new_task(context.message)
            await event_queue.enqueue_event(task)
            logger.debug(f"Created and enqueued new weather task: {task.id}")
        else:
            logger.debug(f"Using existing weather task: {task.id}")
            
        return task
    
    async def _execute_weather_with_streaming(
        self,
        query: str,
        context_id: str,
        event_queue: EventQueue,
        execution_context: WeatherExecutionContext
    ) -> None:
        """
        Thực hiện weather streaming execution với xử lý từng chunk
        """
        execution_context.state = ExecutionState.PROCESSING
        chunk_count = 0
        
        try:
            async for event in self.agent.stream(query, context_id):
                chunk_count += 1
                logger.debug(f"Processing weather chunk {chunk_count} for task {execution_context.task_id}")
                
                # Update state based on event content
                if 'weather' in event.get('content', '').lower():
                    execution_context.state = ExecutionState.FETCHING_WEATHER
                
                # Xử lý event dựa trên trạng thái
                await self._process_weather_stream_event(event, event_queue, execution_context)
                
                # Kiểm tra nếu task đã completed
                if event.get('is_task_complete', False):
                    execution_context.state = ExecutionState.COMPLETING
                    break
                    
                # Kiểm tra nếu cần input từ user
                if event.get('require_user_input', False):
                    execution_context.state = ExecutionState.WAITING_INPUT
                    
        except Exception as e:
            logger.error(f"Error during weather streaming execution: {e}")
            execution_context.error_message = str(e)
            execution_context.state = ExecutionState.ERROR
            raise
            
        logger.info(f"Processed {chunk_count} weather chunks for task {execution_context.task_id}")
    
    async def _process_weather_stream_event(
        self,
        event: Dict[str, Any],
        event_queue: EventQueue,
        execution_context: WeatherExecutionContext
    ) -> None:
        """
        Xử lý từng weather stream event và gửi appropriate A2A events
        """
        try:
            content = event.get('content', '')
            is_task_complete = event.get('is_task_complete', False)
            require_user_input = event.get('require_user_input', False)
            
            # Track weather data fetches
            if any(indicator in content.lower() for indicator in ['weather data', 'fetching', 'temperature', 'forecast']):
                execution_context.weather_data_requested = True
                await self._update_weather_metrics('weather_fetch')
            
            # Tạo agent message
            if content:
                message = new_agent_text_message(content, execution_context.task_id)
                
                # Tạo artifact với weather-specific formatting
                formatted_content = self._format_weather_content(content)
                artifact = new_text_artifact(formatted_content)
                artifact_event = TaskArtifactUpdateEvent(
                    artifact=artifact,
                    message=message
                )
                await event_queue.enqueue_event(artifact_event)
            
            # Xác định trạng thái task và gửi status update
            if is_task_complete:
                await self._send_weather_completion_status(event_queue, execution_context)
            elif require_user_input:
                await self._send_weather_input_required_status(event_queue, execution_context)
            else:
                await self._send_weather_working_status(event_queue, execution_context)
                
        except Exception as e:
            logger.error(f"Error processing weather stream event: {e}")
            raise
    
    def _format_weather_content(self, content: str) -> str:
        """Format weather content cho better presentation"""
        # Thêm weather-specific formatting nếu cần
        if any(keyword in content.lower() for keyword in ['temperature', 'weather', 'forecast']):
            # Có thể thêm icons hoặc formatting
            return f"🌤️ {content}"
        return content
    
    async def _send_weather_completion_status(
        self,
        event_queue: EventQueue,
        execution_context: WeatherExecutionContext
    ) -> None:
        """Gửi weather completion status về A2A Server"""
        status_message = "Weather information retrieved successfully"
        if execution_context.location_detected:
            status_message += f" for {execution_context.location_detected}"
            
        status_event = TaskStatusUpdateEvent(
            status=TaskStatus(state=TaskState.completed),
            message=new_agent_text_message(
                status_message, 
                execution_context.task_id
            )
        )
        await event_queue.enqueue_event(status_event)
        logger.debug(f"Sent weather completion status for task {execution_context.task_id}")
    
    async def _send_weather_input_required_status(
        self,
        event_queue: EventQueue,
        execution_context: WeatherExecutionContext
    ) -> None:
        """Gửi weather input required status về A2A Server"""
        status_message = "Additional information needed"
        if not execution_context.location_detected:
            status_message = "Please specify a location (city, state) within the United States"
            
        status_event = TaskStatusUpdateEvent(
            status=TaskStatus(state=TaskState.input_required),
            message=new_agent_text_message(
                status_message,
                execution_context.task_id
            )
        )
        await event_queue.enqueue_event(status_event)
        logger.debug(f"Sent weather input_required status for task {execution_context.task_id}")
    
    async def _send_weather_working_status(
        self,
        event_queue: EventQueue,
        execution_context: WeatherExecutionContext
    ) -> None:
        """Gửi weather working status về A2A Server"""
        if execution_context.state == ExecutionState.FETCHING_WEATHER:
            status_message = "Fetching weather data..."
        else:
            status_message = "Processing weather request..."
            
        status_event = TaskStatusUpdateEvent(
            status=TaskStatus(state=TaskState.working),
            message=new_agent_text_message(
                status_message,
                execution_context.task_id
            )
        )
        await event_queue.enqueue_event(status_event)
    
    async def _handle_weather_execution_error(
        self,
        error_message: str,
        event_queue: EventQueue,
        execution_context: Optional[WeatherExecutionContext]
    ) -> None:
        """Xử lý lỗi weather và gửi error status về A2A Server"""
        try:
            if execution_context:
                execution_context.state = ExecutionState.ERROR
                execution_context.error_message = error_message
            
            # Weather-specific error formatting
            formatted_error = f"🌩️ {error_message}"
            
            # Gửi artifact với error message
            message = new_agent_text_message(
                formatted_error, 
                execution_context.task_id if execution_context else "unknown"
            )
            artifact = new_text_artifact(formatted_error)
            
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
            
            await self._update_weather_metrics('error')
            
        except Exception as e:
            logger.error(f"Error handling weather execution error: {e}")
    
    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """
        Xử lý yêu cầu hủy weather task (hiện tại không hỗ trợ)
        
        Args:
            context: RequestContext
            event_queue: EventQueue
            
        Raises:
            Exception: Cancel operation not supported
        """
        task_id = context.current_task.id if context.current_task else "unknown"
        logger.warning(f"Cancel requested for weather task {task_id} - not supported")
        
        try:
            # Gửi cancellation message trước khi raise exception
            error_message = "Weather task cancellation is not currently supported"
            message = new_agent_text_message(f"🌩️ {error_message}", task_id)
            
            artifact = new_text_artifact(f"🌩️ {error_message}")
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
            logger.error(f"Error during weather cancel handling: {e}")
        
        raise Exception('cancel not supported')
    
    async def _cleanup_weather_execution_context(self, execution_context: WeatherExecutionContext) -> None:
        """Cleanup weather execution context sau khi hoàn tất"""
        async with self._execution_lock:
            if execution_context.task_id in self._active_executions:
                del self._active_executions[execution_context.task_id]
                logger.debug(f"Cleaned up weather execution context for task {execution_context.task_id}")
    
    async def _update_weather_metrics(self, event_type: str) -> None:
        """Cập nhật weather performance metrics"""
        try:
            if event_type == 'start':
                self._metrics['total_weather_queries'] += 1
                self._metrics['last_query_time'] = time.time()
            elif event_type == 'success':
                self._metrics['successful_queries'] += 1
            elif event_type == 'error':
                self._metrics['failed_queries'] += 1
            elif event_type == 'weather_fetch':
                self._metrics['weather_data_fetches'] += 1
                
            # Tính success rate và location detection rate
            if self._metrics['total_weather_queries'] > 0:
                success_rate = self._metrics['successful_queries'] / self._metrics['total_weather_queries']
                
                # Calculate location detection rate
                location_detected_count = sum(
                    1 for ctx in self._active_executions.values() 
                    if ctx.location_detected
                )
                total_active = len(self._active_executions)
                if total_active > 0:
                    self._metrics['location_detection_rate'] = location_detected_count / total_active
                
                logger.debug(f"Weather success rate: {success_rate:.2%}, Location detection: {self._metrics['location_detection_rate']:.2%}")
                
        except Exception as e:
            logger.warning(f"Error updating weather metrics: {e}")
    
    def get_weather_execution_stats(self) -> Dict[str, Any]:
        """Trả về thống kê weather execution"""
        active_count = len(self._active_executions)
        return {
            'active_weather_queries': active_count,
            'total_weather_queries': self._metrics['total_weather_queries'],
            'successful_queries': self._metrics['successful_queries'],
            'failed_queries': self._metrics['failed_queries'],
            'success_rate': (
                self._metrics['successful_queries'] / self._metrics['total_weather_queries']
                if self._metrics['total_weather_queries'] > 0 else 0
            ),
            'location_detection_rate': self._metrics['location_detection_rate'],
            'weather_data_fetches': self._metrics['weather_data_fetches'],
            'last_query_time': self._metrics['last_query_time'],
            'agent_info': self.agent.get_agent_info()
        }
    
    def get_active_weather_executions(self) -> List[Dict[str, Any]]:
        """Trả về danh sách active weather executions"""
        return [
            {
                'task_id': ctx.task_id,
                'context_id': ctx.context_id,
                'state': ctx.state.value,
                'duration': ctx.execution_duration,
                'retry_count': ctx.retry_count,
                'location_detected': ctx.location_detected,
                'weather_data_requested': ctx.weather_data_requested,
                'query_preview': ctx.user_query[:100] + "..." if len(ctx.user_query) > 100 else ctx.user_query
            }
            for ctx in self._active_executions.values()
        ]
    
    async def health_check(self) -> Dict[str, Any]:
        """Kiểm tra health của weather executor và agent"""
        try:
            # Kiểm tra agent health
            agent_health = await self.agent.health_check()
            
            # Kiểm tra executor state
            active_executions = len(self._active_executions)
            
            is_healthy = (
                agent_health.get('status') == 'healthy' and
                active_executions < 50 and  # Weather queries should be faster
                agent_health.get('weather_tools_available', False)
            )
            
            return {
                'status': 'healthy' if is_healthy else 'unhealthy',
                'executor': {
                    'active_weather_queries': active_executions,
                    'total_queries': self._metrics['total_weather_queries'],
                    'success_rate': (
                        self._metrics['successful_queries'] / self._metrics['total_weather_queries']
                        if self._metrics['total_weather_queries'] > 0 else 0
                    ),
                    'location_detection_rate': self._metrics['location_detection_rate']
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
    async def weather_execution_context_manager(self, context: RequestContext):
        """Context manager để quản lý weather execution lifecycle"""
        execution_context = await self._create_weather_execution_context(context)
        try:
            yield execution_context
        finally:
            await self._cleanup_weather_execution_context(execution_context)

# Factory function
def create_weather_agent_executor(
    mcp_tools: List[Any],
    model_name: Optional[str] = None,
    **kwargs
) -> WeatherAgentExecutor:
    """
    Factory function để tạo WeatherAgentExecutor
    
    Args:
        mcp_tools: Danh sách MCP tools cho weather
        model_name: Tên model (optional, default: gemini-2.0-flash-exp)
        **kwargs: Additional configuration options
        
    Returns:
        Configured WeatherAgentExecutor instance
    """
    return WeatherAgentExecutor(
        mcp_tools=mcp_tools,
        model_name=model_name,
        **kwargs
    )

if __name__ == "__main__":
    # Example usage and testing
    async def test_weather_executor():
        # Mock setup for testing
        mock_tools = []
        
        try:
            executor = create_weather_agent_executor(mock_tools)
            
            # Health check
            health = await executor.health_check()
            print(f"Weather executor health: {health}")
            
            # Stats
            stats = executor.get_weather_execution_stats()
            print(f"Weather executor stats: {stats}")
            
        except Exception as e:
            print(f"Weather executor test failed: {e}")
    
    asyncio.run(test_weather_executor())