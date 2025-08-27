"""
Remote Agent Connection Module
Quản lý kết nối và giao tiếp giữa Host Agent và các Remote Agents
thông qua giao thức A2A (Agent-to-Agent)
"""

from collections.abc import Callable
from typing import Optional, Dict, Any
import asyncio
import logging
import time
from contextlib import asynccontextmanager

import httpx
from a2a.client import A2AClient
from a2a.types import (
    AgentCard,
    SendMessageRequest, 
    SendMessageResponse,
    Task,
    TaskArtifactUpdateEvent,
    TaskStatusUpdateEvent,
)

# Cấu hình logging
logger = logging.getLogger(__name__)

# Type definitions
TaskCallbackArg = Task | TaskStatusUpdateEvent | TaskArtifactUpdateEvent
TaskUpdateCallback = Callable[[TaskCallbackArg, AgentCard], Task]

class ConnectionError(Exception):
    """Lỗi kết nối với Remote Agent"""
    pass

class RemoteAgentConnections:
    """
    Quản lý kết nối đến các Remote Agents với các tối ưu hóa:
    - Connection pooling
    - Retry mechanism
    - Health check
    - Performance monitoring
    """
    
    def __init__(
        self, 
        agent_card: AgentCard, 
        agent_url: str,
        timeout: int = 30,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        health_check_interval: int = 60
    ):
        """
        Khởi tạo kết nối với Remote Agent
        
        Args:
            agent_card: Thông tin định danh agent
            agent_url: URL endpoint của agent
            timeout: Thời gian timeout (giây)
            max_retries: Số lần retry tối đa
            retry_delay: Thời gian delay giữa các lần retry
            health_check_interval: Khoảng thời gian health check
        """
        self.agent_card = agent_card
        self.agent_url = agent_url
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.health_check_interval = health_check_interval
        
        # Connection state
        self._is_connected = False
        self._last_health_check = 0
        self._connection_stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'avg_response_time': 0.0
        }
        
        # HTTP Client configuration với connection pooling
        # Use HTTP/1.1 by default to avoid requiring the 'h2' package.
        # Enable HTTP/2 only if explicitly requested and available.
        use_http2 = False
        try:
            import os
            use_http2 = os.getenv('A2A_HTTP2', 'false').lower() in ('1', 'true', 'yes')
            if use_http2:
                import h2  # noqa: F401
        except Exception:
            use_http2 = False
        
        self._httpx_client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout),
            limits=httpx.Limits(
                max_keepalive_connections=10,
                max_connections=20,
                keepalive_expiry=30
            ),
            http2=use_http2
        )
        
        # A2A Client
        self.agent_client = A2AClient(
            self._httpx_client,
            agent_card,
            url=agent_url
        )
        
        logger.info(f"Khởi tạo kết nối đến agent: {agent_card.name} tại {agent_url}")
    
    @property
    def card(self) -> AgentCard:
        """Getter cho agent card"""
        return self.agent_card
    
    @property
    def is_healthy(self) -> bool:
        """Kiểm tra trạng thái healthy của connection"""
        return self._is_connected and (
            time.time() - self._last_health_check < self.health_check_interval
        )
    
    @property
    def connection_stats(self) -> Dict[str, Any]:
        """Thống kê hiệu suất kết nối"""
        return self._connection_stats.copy()
    
    def get_agent(self) -> AgentCard:
        """
        Trả về metadata của Remote Agent
        
        Returns:
            AgentCard: Thông tin agent
        """
        return self.agent_card
    
    async def health_check(self) -> bool:
        """
        Thực hiện health check cho Remote Agent
        
        Returns:
            bool: True nếu agent healthy
        """
        try:
            # Gửi ping request đơn giản
            response = await self._httpx_client.get(
                f"{self.agent_url}/health",
                timeout=5.0
            )
            
            self._is_connected = response.status_code == 200
            self._last_health_check = time.time()
            
            if self._is_connected:
                logger.debug(f"Health check OK cho agent: {self.agent_card.name}")
            else:
                logger.warning(f"Health check failed cho agent: {self.agent_card.name}")
                
            return self._is_connected
            
        except Exception as e:
            logger.error(f"Health check error cho agent {self.agent_card.name}: {e}")
            self._is_connected = False
            return False
    
    async def send_message_with_retry(
        self, 
        message_request: SendMessageRequest
    ) -> SendMessageResponse:
        """
        Gửi message với retry mechanism
        
        Args:
            message_request: Request cần gửi
            
        Returns:
            SendMessageResponse: Phản hồi từ agent
            
        Raises:
            ConnectionError: Nếu không thể kết nối sau max_retries
        """
        last_exception = None
        
        for attempt in range(self.max_retries + 1):
            try:
                start_time = time.time()
                
                # Thực hiện health check nếu cần
                if not self.is_healthy:
                    await self.health_check()
                
                # Gửi message
                response = await self.agent_client.send_message(message_request)
                
                # Update statistics
                end_time = time.time()
                response_time = end_time - start_time
                self._update_stats(success=True, response_time=response_time)
                
                logger.info(
                    f"Message gửi thành công đến {self.agent_card.name} "
                    f"(attempt {attempt + 1}, {response_time:.2f}s)"
                )
                
                return response
                
            except Exception as e:
                last_exception = e
                self._update_stats(success=False)
                
                if attempt < self.max_retries:
                    wait_time = self.retry_delay * (2 ** attempt)  # Exponential backoff
                    logger.warning(
                        f"Attempt {attempt + 1} failed cho {self.agent_card.name}: {e}. "
                        f"Retry trong {wait_time}s..."
                    )
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(
                        f"Tất cả attempts failed cho {self.agent_card.name}: {e}"
                    )
        
        raise ConnectionError(
            f"Không thể kết nối đến {self.agent_card.name} sau {self.max_retries} attempts: "
            f"{last_exception}"
        )
    
    async def send_message(
        self, 
        message_request: SendMessageRequest
    ) -> SendMessageResponse:
        """
        Phương thức chính để gửi message đến Remote Agent
        
        Args:
            message_request: Request theo chuẩn A2A
            
        Returns:
            SendMessageResponse: Response từ agent
        """
        return await self.send_message_with_retry(message_request)
    
    def _update_stats(self, success: bool, response_time: float = 0.0):
        """Cập nhật thống kê kết nối"""
        self._connection_stats['total_requests'] += 1
        
        if success:
            self._connection_stats['successful_requests'] += 1
            # Cập nhật average response time
            total_successful = self._connection_stats['successful_requests']
            current_avg = self._connection_stats['avg_response_time']
            self._connection_stats['avg_response_time'] = (
                (current_avg * (total_successful - 1) + response_time) / total_successful
            )
        else:
            self._connection_stats['failed_requests'] += 1
    
    async def close(self):
        """Đóng kết nối và cleanup resources"""
        try:
            await self._httpx_client.aclose()
            logger.info(f"Đã đóng kết nối đến agent: {self.agent_card.name}")
        except Exception as e:
            logger.error(f"Lỗi khi đóng kết nối: {e}")
    
    async def __aenter__(self):
        """Context manager entry"""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        await self.close()


class RemoteAgentConnectionManager:
    """
    Quản lý nhiều Remote Agent Connections với load balancing
    """
    
    def __init__(self):
        self._connections: Dict[str, RemoteAgentConnections] = {}
        self._connection_pool: Dict[str, list[RemoteAgentConnections]] = {}
    
    def add_agent(
        self, 
        agent_id: str, 
        agent_card: AgentCard, 
        agent_url: str,
        **kwargs
    ) -> RemoteAgentConnections:
        """
        Thêm agent connection vào manager
        
        Args:
            agent_id: ID duy nhất của agent
            agent_card: Thông tin agent
            agent_url: URL endpoint
            **kwargs: Các tham số bổ sung
            
        Returns:
            RemoteAgentConnections: Connection đã tạo
        """
        connection = RemoteAgentConnections(agent_card, agent_url, **kwargs)
        self._connections[agent_id] = connection
        
        # Khởi tạo pool cho agent type này
        agent_type = agent_card.name
        if agent_type not in self._connection_pool:
            self._connection_pool[agent_type] = []
        self._connection_pool[agent_type].append(connection)
        
        logger.info(f"Đã thêm agent connection: {agent_id}")
        return connection
    
    def get_connection(self, agent_id: str) -> Optional[RemoteAgentConnections]:
        """Lấy connection theo ID"""
        return self._connections.get(agent_id)
    
    def get_best_connection(self, agent_type: str) -> Optional[RemoteAgentConnections]:
        """
        Lấy connection tốt nhất cho agent type (load balancing)
        
        Args:
            agent_type: Loại agent
            
        Returns:
            RemoteAgentConnections: Connection tốt nhất hoặc None
        """
        connections = self._connection_pool.get(agent_type, [])
        if not connections:
            return None
        
        # Chọn connection có response time tốt nhất và healthy
        healthy_connections = [conn for conn in connections if conn.is_healthy]
        if not healthy_connections:
            # Fallback to any connection
            healthy_connections = connections
        
        return min(
            healthy_connections,
            key=lambda conn: conn.connection_stats['avg_response_time']
        )
    
    async def close_all(self):
        """Đóng tất cả connections"""
        for connection in self._connections.values():
            await connection.close()
        self._connections.clear()
        self._connection_pool.clear()


# Utility functions
@asynccontextmanager
async def create_remote_connection(
    agent_card: AgentCard, 
    agent_url: str, 
    **kwargs
):
    """
    Context manager để tạo và quản lý remote connection
    
    Args:
        agent_card: Thông tin agent
        agent_url: URL endpoint
        **kwargs: Các tham số bổ sung
        
    Yields:
        RemoteAgentConnections: Connection đã tạo
    """
    connection = RemoteAgentConnections(agent_card, agent_url, **kwargs)
    try:
        yield connection
    finally:
        await connection.close()


def create_connection_manager() -> RemoteAgentConnectionManager:
    """
    Factory function để tạo connection manager
    
    Returns:
        RemoteAgentConnectionManager: Manager instance
    """
    return RemoteAgentConnectionManager()