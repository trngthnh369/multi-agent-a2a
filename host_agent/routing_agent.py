"""
RoutingAgent - Agent trung tâm định tuyến
Quản lý và điều phối các tác vụ đến các Remote Agents chuyên biệt
"""

import asyncio
import json
import os
import uuid
import logging
from typing import Any, Dict, List, Optional, Union
from datetime import datetime
from contextlib import asynccontextmanager

import httpx
from a2a.client import A2ACardResolver
from a2a.types import (
    AgentCard,
    SendMessageRequest,
    SendMessageResponse,
)

from .remote_agent_connection import (
    RemoteAgentConnections, 
    RemoteAgentConnectionManager,
    create_connection_manager
)

from google.adk import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.tool_context import ToolContext

# Cấu hình logging
logger = logging.getLogger(__name__)

class RoutingAgentError(Exception):
    """Lỗi liên quan đến RoutingAgent"""
    pass

class AgentNotFoundError(RoutingAgentError):
    """Lỗi khi không tìm thấy agent"""
    pass

class RoutingAgent:
    """
    Agent trung tâm có khả năng định tuyến yêu cầu đến các Remote Agents
    với các tối ưu hóa về performance, reliability và monitoring
    """
    
    def __init__(
        self, 
        task_callback=None,
        model_name: str = 'gemini-2.0-flash-exp',
        max_concurrent_tasks: int = 5,
        default_timeout: int = 30
    ):
        """
        Khởi tạo RoutingAgent
        
        Args:
            task_callback: Callback function cho task updates
            model_name: Tên model LLM sử dụng
            max_concurrent_tasks: Số lượng tác vụ đồng thời tối đa
            default_timeout: Timeout mặc định cho HTTP requests
        """
        self.task_callback = task_callback
        self.model_name = model_name
        self.max_concurrent_tasks = max_concurrent_tasks
        self.default_timeout = default_timeout
        
        # Connection management
        self.connection_manager = create_connection_manager()
        self.cards: Dict[str, AgentCard] = {}
        self.agents_description = ""
        
        # Session management
        self.active_sessions: Dict[str, Dict[str, Any]] = {}
        
        # Performance monitoring
        self.routing_stats = {
            'total_requests': 0,
            'successful_routes': 0,
            'failed_routes': 0,
            'avg_response_time': 0.0,
            'agents_usage': {}
        }
        
        # Semaphore để giới hạn concurrent tasks
        self._task_semaphore = asyncio.Semaphore(max_concurrent_tasks)
        
        # Base URL cho A2A resolver (có thể cấu hình qua env)
        self.a2a_base_url = os.getenv('A2A_BASE_URL', '')
        
        logger.info(f"RoutingAgent khởi tạo với model: {model_name}")
    
    async def initialize(self, remote_agent_addresses: List[str]) -> None:
        """
        Khởi tạo bất đồng bộ các kết nối đến Remote Agents
        
        Args:
            remote_agent_addresses: Danh sách địa chỉ các Remote Agents
        """
        await self._async_init_components(remote_agent_addresses)
        self._build_agents_description()
        logger.info(f"RoutingAgent đã khởi tạo {len(self.cards)} agents")
    
    async def _async_init_components(self, remote_agent_addresses: List[str]) -> None:
        """
        Khởi tạo kết nối đến các Remote Agents với error handling
        
        Args:
            remote_agent_addresses: Danh sách địa chỉ agents
        """
        successful_connections = 0
        failed_connections = 0
        
        async with httpx.AsyncClient(timeout=self.default_timeout) as client:
            # Tạo tasks cho parallel initialization
            tasks = []
            for address in remote_agent_addresses:
                task = self._init_single_agent(client, address)
                tasks.append(task)
            
            # Chờ tất cả tasks hoàn thành
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for i, result in enumerate(results):
                address = remote_agent_addresses[i]
                if isinstance(result, Exception):
                    logger.error(f"Không thể khởi tạo agent tại {address}: {result}")
                    failed_connections += 1
                else:
                    successful_connections += 1
                    logger.info(f"Đã kết nối thành công đến {address}")
        
        logger.info(
            f"Khởi tạo hoàn thành: {successful_connections} thành công, "
            f"{failed_connections} thất bại"
        )
        
        if successful_connections == 0:
            raise RoutingAgentError("Không thể kết nối đến bất kỳ Remote Agent nào")
    
    async def _fetch_agent_card(self, client: httpx.AsyncClient, address: str) -> AgentCard:
        """Fetch AgentCard JSON from common endpoints on the agent server.
        Tries several well-known paths and returns the first successful parse.
        """
        base = address.rstrip('/')
        candidates = [
            '/',
            '/agent',
            '/agent/',
            '/a2a/agent',
            '/a2a/agent/',
            '/agent-card',
            '/agent-card/',
            '/card',
            '/card/',
            '/metadata',
            '/metadata/',
            '/.well-known/agent.json',
        ]
        last_error: Optional[Exception] = None
        for path in candidates:
            url = f"{base}{path}"
            try:
                resp = await client.get(url, headers={"Accept": "application/json"})
                if resp.status_code in (404, 405):
                    # Not here; try next candidate
                    continue
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, dict):
                    continue
                # Common nesting keys
                if 'agentCard' in data and isinstance(data['agentCard'], dict):
                    data = data['agentCard']
                elif 'agent_card' in data and isinstance(data['agent_card'], dict):
                    data = data['agent_card']
                # Basic sanity check
                if 'name' in data and 'description' in data:
                    return AgentCard(**data)
            except Exception as e:
                last_error = e
                continue
        # If nothing worked, raise the last error or a generic one
        if last_error:
            raise last_error
        raise ValueError(f"Không tìm thấy AgentCard tại {address} qua các endpoint thử nghiệm")
    
    async def _init_single_agent(
        self, 
        client: httpx.AsyncClient, 
        address: str
    ) -> None:
        """
        Khởi tạo kết nối đến một Remote Agent
        
        Args:
            client: httpx.AsyncClient instance
            address: Địa chỉ của agent
        """
        try:
            # Lấy thông tin agent card (trực tiếp qua HTTP, tránh phụ thuộc vào resolver API)
            card = await self._fetch_agent_card(client, address)
            
            # Tạo connection
            connection = self.connection_manager.add_agent(
                agent_id=f"{card.name}_{uuid.uuid4().hex[:8]}",
                agent_card=card,
                agent_url=address,
                timeout=self.default_timeout
            )
            
            # Lưu trữ metadata
            self.cards[card.name] = card
            
            # Initialize usage stats
            self.routing_stats['agents_usage'][card.name] = {
                'total_requests': 0,
                'successful_requests': 0,
                'avg_response_time': 0.0
            }
            
            logger.debug(f"Đã khởi tạo agent: {card.name}")
            
        except Exception as e:
            logger.error(f"Lỗi khi khởi tạo agent tại {address}: {e}")
            raise
    
    def _build_agents_description(self) -> None:
        """Xây dựng mô tả các agents có sẵn (an toàn với nhiều cấu trúc AgentCard)"""
        descriptions = []
        for card in self.cards.values():
            desc = f"- **{getattr(card, 'name', 'Unknown')}**: {getattr(card, 'description', '')}"

            # Collect capabilities (handle object with boolean fields)
            capabilities_texts: List[str] = []
            caps = getattr(card, 'capabilities', None)
            if caps:
                # Common capability flags
                for attr in ['streaming', 'pushNotifications', 'multiModalInput', 'multiModalOutput']:
                    try:
                        if bool(getattr(caps, attr, False)):
                            capabilities_texts.append(attr)
                    except Exception:
                        continue
                # If caps is already an iterable of strings, join safely
                if not capabilities_texts and isinstance(caps, (list, tuple)):
                    capabilities_texts = [str(x) for x in caps if isinstance(x, (str, int))]

            # Collect skill names if available
            skill_names: List[str] = []
            skills = getattr(card, 'skills', None)
            if skills and isinstance(skills, (list, tuple)):
                for s in skills:
                    try:
                        name = getattr(s, 'name', None) or getattr(s, 'id', None)
                        if name:
                            skill_names.append(str(name))
                    except Exception:
                        continue

            extras: List[str] = []
            if capabilities_texts:
                extras.append(f"Khả năng: {', '.join(capabilities_texts)}")
            if skill_names:
                extras.append(f"Kỹ năng: {', '.join(skill_names)}")

            if extras:
                desc += f" ({'; '.join(extras)})"

            descriptions.append(desc)
        self.agents_description = "\n".join(descriptions)
        logger.debug(f"Agents description: {self.agents_description}")
    
    def create_agent(self) -> Agent:
        """
        Tạo Agent instance với cấu hình tối ưu
        
        Returns:
            Agent: Agent instance đã được cấu hình
        """
        return Agent(
            model=self.model_name,
            name='RoutingAgent',
            instruction=self._get_root_instruction,
            tools=[self.send_message, self.get_agent_status, self.list_agents],
            before_model_callback=self._before_model_callback,
            after_model_callback=self._after_model_callback,
        )
    
    def _get_root_instruction(self, context: ReadonlyContext) -> str:
        """
        Sinh instruction cho LLM với context động
        
        Args:
            context: Readonly context từ ADK
            
        Returns:
            str: Instruction string
        """
        current_session_info = self._get_session_info(context)
        
        return f"""
**Role:** You are an advanced Routing Delegator Agent responsible for intelligently routing user requests to specialized agents.

**Core Responsibilities:**
1. **Request Analysis:** Analyze user queries to understand intent, context, and requirements
2. **Agent Selection:** Choose the most appropriate agent based on query type and agent capabilities  
3. **Task Delegation:** Use 'send_message' tool to forward tasks to selected agents
4. **Context Management:** Maintain conversation context and session continuity
5. **Response Coordination:** Aggregate and present responses from agents to users

**Available Agents:**
{self.agents_description}

**Current Session Info:**
- Session ID: {current_session_info.get('session_id', 'New')}
- Active Agent: {current_session_info.get('active_agent', 'None')}
- Request Count: {current_session_info.get('request_count', 0)}

**Routing Guidelines:**
- For weather queries → Use Weather Agent
- For accommodation/travel queries → Use Airbnb Agent  
- For multi-domain queries → Route to most relevant primary agent
- Maintain context when switching between agents
- Always provide clear, comprehensive responses to users

**Quality Standards:**
- Don't ask users for clarification unless absolutely necessary
- Provide complete responses by combining agent outputs
- Handle errors gracefully and suggest alternatives
- Monitor response quality and agent performance

**Tools Available:**
- send_message: Route tasks to specific agents
- get_agent_status: Check agent health and performance  
- list_agents: Get current agent capabilities

Remember: You are the orchestrator. Users should receive seamless, intelligent responses regardless of which backend agents are involved.
        """.strip()
    
    def _get_session_info(self, context: ReadonlyContext) -> Dict[str, Any]:
        """
        Lấy thông tin session hiện tại
        
        Args:
            context: Readonly context
            
        Returns:
            Dict[str, Any]: Thông tin session
        """
        state = context.state
        session_id = state.get('session_id', str(uuid.uuid4()))
        
        return {
            'session_id': session_id,
            'active_agent': state.get('active_agent', 'None'),
            'request_count': state.get('request_count', 0),
            'session_start_time': state.get('session_start_time'),
        }
    
    def _before_model_callback(
        self, 
        callback_context: CallbackContext, 
        llm_request: Any
    ) -> None:
        """
        Callback trước khi gọi model - khởi tạo session
        
        Args:
            callback_context: Context callback
            llm_request: Request đến LLM
        """
        state = callback_context.state
        
        # Khởi tạo session nếu cần
        if not state.get('session_active'):
            session_id = str(uuid.uuid4())
            state.update({
                'session_id': session_id,
                'session_active': True,
                'session_start_time': datetime.now().isoformat(),
                'request_count': 0
            })
            
            # Lưu session info
            self.active_sessions[session_id] = {
                'start_time': datetime.now(),
                'last_activity': datetime.now(),
                'total_requests': 0,
                'agents_used': set()
            }
            
            logger.info(f"Khởi tạo session mới: {session_id}")
        
        # Cập nhật request count
        state['request_count'] = state.get('request_count', 0) + 1
        
        # Update session activity
        session_id = state['session_id']
        if session_id in self.active_sessions:
            self.active_sessions[session_id]['last_activity'] = datetime.now()
            self.active_sessions[session_id]['total_requests'] += 1
    
    def _after_model_callback(
        self, 
        callback_context: CallbackContext, 
        llm_response: Any
    ) -> None:
        """
        Callback sau khi model phản hồi - cleanup và logging
        
        Args:
            callback_context: Context callback  
            llm_response: Response từ LLM
        """
        # Log performance metrics nếu cần
        session_id = callback_context.state.get('session_id')
        if session_id and session_id in self.active_sessions:
            session_info = self.active_sessions[session_id]
            duration = (datetime.now() - session_info['last_activity']).total_seconds()
            
            if duration > 0.1:  # Log nếu response time > 100ms
                logger.debug(f"Model response time for session {session_id}: {duration:.2f}s")
    
    async def send_message(
        self, 
        agent_name: str, 
        task: str, 
        tool_context: ToolContext
    ) -> str:
        """
        Công cụ chính để gửi message đến Remote Agents
        
        Args:
            agent_name: Tên agent đích
            task: Nội dung tác vụ
            tool_context: Tool context từ ADK
            
        Returns:
            str: Kết quả từ agent
            
        Raises:
            AgentNotFoundError: Nếu không tìm thấy agent
        """
        async with self._task_semaphore:
            start_time = datetime.now()
            
            try:
                # Validate agent existence
                if agent_name not in self.cards:
                    available_agents = list(self.cards.keys())
                    raise AgentNotFoundError(
                        f"Agent '{agent_name}' không tồn tại. "
                        f"Agents có sẵn: {available_agents}"
                    )
                
                # Get best connection for this agent type
                connection = self.connection_manager.get_best_connection(agent_name)
                if not connection:
                    raise RoutingAgentError(f"Không có connection khả dụng cho {agent_name}")
                
                # Chuẩn bị message request
                message_request = self._create_message_request(task, tool_context)
                
                # Gửi message với monitoring
                logger.info(f"Routing task đến {agent_name}: {task[:100]}...")
                response = await connection.send_message(message_request)
                
                # Cập nhật state và stats
                self._update_routing_stats(agent_name, success=True, start_time=start_time)
                self._update_session_state(tool_context, agent_name)
                
                # Extract result
                result = self._extract_response_result(response)
                
                logger.info(f"Nhận phản hồi từ {agent_name}: {len(result)} chars")
                return result
                
            except Exception as e:
                # Cập nhật error stats
                self._update_routing_stats(agent_name, success=False, start_time=start_time)
                
                logger.error(f"Lỗi khi gửi message đến {agent_name}: {e}")
                
                # Return user-friendly error message
                return f"Xin lỗi, đã xảy ra lỗi khi xử lý yêu cầu với {agent_name}. " \
                       f"Vui lòng thử lại sau. Chi tiết: {str(e)}"
    
    def _create_message_request(
        self, 
        task: str, 
        tool_context: ToolContext
    ) -> SendMessageRequest:
        """
        Tạo SendMessageRequest từ task và context
        
        Args:
            task: Nội dung task
            tool_context: Tool context
            
        Returns:
            SendMessageRequest: Request object
        """
        message_id = str(uuid.uuid4())
        session_id = tool_context.state.get('session_id', str(uuid.uuid4()))
        
        payload = {
            'message': {
                'role': 'user',
                'parts': [{'type': 'text', 'text': task}],
                'messageId': message_id
            },
            'metadata': {
                'session_id': session_id,
                'timestamp': datetime.now().isoformat(),
                'routing_agent': 'RoutingAgent'
            }
        }
        
        return SendMessageRequest(**payload)
    
    def _extract_response_result(self, response: SendMessageResponse) -> str:
        """
        Trích xuất kết quả từ response
        
        Args:
            response: Response từ agent
            
        Returns:
            str: Kết quả đã được xử lý
        """
        try:
            if hasattr(response, 'root') and hasattr(response.root, 'result'):
                return str(response.root.result)
            elif hasattr(response, 'result'):
                return str(response.result)
            else:
                return str(response)
        except Exception as e:
            logger.warning(f"Không thể extract result từ response: {e}")
            return "Đã nhận phản hồi nhưng không thể xử lý định dạng."
    
    def _update_routing_stats(
        self, 
        agent_name: str, 
        success: bool, 
        start_time: datetime
    ) -> None:
        """
        Cập nhật thống kê routing
        
        Args:
            agent_name: Tên agent
            success: Thành công hay không
            start_time: Thời gian bắt đầu
        """
        response_time = (datetime.now() - start_time).total_seconds()
        
        # Update global stats
        self.routing_stats['total_requests'] += 1
        if success:
            self.routing_stats['successful_routes'] += 1
        else:
            self.routing_stats['failed_routes'] += 1
        
        # Update average response time
        total_successful = self.routing_stats['successful_routes']
        if success and total_successful > 0:
            current_avg = self.routing_stats['avg_response_time']
            self.routing_stats['avg_response_time'] = (
                (current_avg * (total_successful - 1) + response_time) / total_successful
            )
        
        # Update agent-specific stats
        if agent_name in self.routing_stats['agents_usage']:
            agent_stats = self.routing_stats['agents_usage'][agent_name]
            agent_stats['total_requests'] += 1
            
            if success:
                agent_stats['successful_requests'] += 1
                successful_reqs = agent_stats['successful_requests']
                current_avg = agent_stats['avg_response_time']
                agent_stats['avg_response_time'] = (
                    (current_avg * (successful_reqs - 1) + response_time) / successful_reqs
                )
    
    def _update_session_state(
        self, 
        tool_context: ToolContext, 
        agent_name: str
    ) -> None:
        """
        Cập nhật trạng thái session
        
        Args:
            tool_context: Tool context
            agent_name: Tên agent được sử dụng
        """
        state = tool_context.state
        state['active_agent'] = agent_name
        state['last_agent_used'] = agent_name
        state['last_request_time'] = datetime.now().isoformat()
        
        # Update session tracking
        session_id = state.get('session_id')
        if session_id and session_id in self.active_sessions:
            self.active_sessions[session_id]['agents_used'].add(agent_name)
    
    async def get_agent_status(self, tool_context: ToolContext) -> str:
        """
        Tool để kiểm tra trạng thái các agents
        
        Args:
            tool_context: Tool context
            
        Returns:
            str: Báo cáo trạng thái
        """
        status_report = ["📊 **Agent Status Report**\n"]
        
        for agent_name, card in self.cards.items():
            connection = self.connection_manager.get_best_connection(agent_name)
            
            if connection:
                stats = connection.connection_stats
                is_healthy = connection.is_healthy
                
                status = "🟢 Healthy" if is_healthy else "🔴 Unhealthy"
                status_report.append(
                    f"**{agent_name}:** {status}\n"
                    f"  - Success Rate: {stats['successful_requests']}/{stats['total_requests']}\n"
                    f"  - Avg Response Time: {stats['avg_response_time']:.2f}s\n"
                )
            else:
                status_report.append(f"**{agent_name}:** 🔴 No Connection\n")
        
        return "\n".join(status_report)
    
    def list_agents(self, tool_context: ToolContext) -> str:
        """
        Tool để liệt kê các agents có sẵn
        
        Args:
            tool_context: Tool context
            
        Returns:
            str: Danh sách agents
        """
        agent_list = ["🤖 **Available Agents**\n"]
        
        for name, card in self.cards.items():
            usage_stats = self.routing_stats['agents_usage'].get(name, {})
            total_requests = usage_stats.get('total_requests', 0)
            
            agent_list.append(
                f"**{name}**\n"
                f"  - Description: {card.description}\n"
                f"  - Total Requests: {total_requests}\n"
            )
        
        return "\n".join(agent_list)
    
    def get_routing_statistics(self) -> Dict[str, Any]:
        """
        Lấy thống kê routing
        
        Returns:
            Dict[str, Any]: Thống kê chi tiết
        """
        return {
            'routing_stats': self.routing_stats.copy(),
            'active_sessions': len(self.active_sessions),
            'total_agents': len(self.cards),
            'connection_stats': {
                name: self.connection_manager.get_connection(f"{name}_*")
                for name in self.cards.keys()
            }
        }
    
    async def cleanup_sessions(self, max_inactive_hours: int = 24) -> None:
        """
        Dọn dẹp các sessions không hoạt động
        
        Args:
            max_inactive_hours: Số giờ tối đa không hoạt động
        """
        current_time = datetime.now()
        expired_sessions = []
        
        for session_id, session_info in self.active_sessions.items():
            inactive_time = current_time - session_info['last_activity']
            if inactive_time.total_seconds() > max_inactive_hours * 3600:
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            del self.active_sessions[session_id]
            logger.info(f"Đã cleanup session: {session_id}")
    
    async def shutdown(self) -> None:
        """Shutdown graceful cho RoutingAgent"""
        logger.info("Shutting down RoutingAgent...")
        await self.connection_manager.close_all()
        self.active_sessions.clear()
        logger.info("RoutingAgent shutdown hoàn tất")


# Utility functions
async def create_routing_agent(
    remote_agent_addresses: List[str],
    **kwargs
) -> RoutingAgent:
    """
    Factory function để tạo RoutingAgent đã được khởi tạo
    
    Args:
        remote_agent_addresses: Danh sách địa chỉ Remote Agents
        **kwargs: Các tham số bổ sung
        
    Returns:
        RoutingAgent: Agent đã được khởi tạo
    """
    routing_agent = RoutingAgent(**kwargs)
    await routing_agent.initialize(remote_agent_addresses)
    return routing_agent

def _get_initialized_routing_agent_sync(
    remote_agent_addresses: List[str],
    **kwargs
) -> Agent:
    """
    Hàm tiện ích để khởi tạo RoutingAgent đồng bộ
    
    Args:
        remote_agent_addresses: Danh sách địa chỉ agents
        **kwargs: Các tham số bổ sung
        
    Returns:
        Agent: ADK Agent instance
    """
    async def _async_main():
        routing_agent = await create_routing_agent(
            remote_agent_addresses, 
            **kwargs
        )
        return routing_agent.create_agent()
    
    return asyncio.run(_async_main())

@asynccontextmanager
async def routing_agent_context(
    remote_agent_addresses: List[str],
    **kwargs
):
    """
    Context manager để quản lý lifecycle của RoutingAgent
    
    Args:
        remote_agent_addresses: Danh sách địa chỉ agents
        **kwargs: Các tham số bổ sung
        
    Yields:
        RoutingAgent: Agent instance
    """
    routing_agent = None
    try:
        routing_agent = await create_routing_agent(
            remote_agent_addresses, 
            **kwargs
        )
        yield routing_agent
    finally:
        if routing_agent:
            await routing_agent.shutdown()