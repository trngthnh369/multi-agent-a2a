from langchain_core.runnables.config import RunnableConfig
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
import logging
import os
import httpx
from typing import Any, AsyncIterable, Literal, Dict, Optional
import asyncio
from contextlib import asynccontextmanager

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Khởi tạo memory saver global
memory = MemorySaver()

class ResponseFormat(BaseModel):
    """Format chuẩn cho phản hồi A2A"""
    status: Literal['input_required', 'completed', 'error'] = 'input_required'
    message: str
    
    class Config:
        json_encoders = {
            # Đảm bảo JSON serialization hoạt động tốt
        }

class AirbnbAgent:
    """
    Agent chuyên xử lý các truy vấn liên quan đến Airbnb
    Tương thích với giao thức A2A và sử dụng MCP tools
    """
    
    SYSTEM_INSTRUCTION = """You are a specialized Airbnb assistant that helps users find and book accommodations.
    
    Your capabilities include:
    - Searching for available properties based on location, dates, and preferences
    - Providing detailed information about listings (amenities, photos, reviews)
    - Helping with booking processes and requirements
    - Answering questions about Airbnb policies and procedures
    - Recommending properties based on user needs and budget
    
    Guidelines:
    - Always ask for essential details if missing (location, check-in/out dates, number of guests)
    - Provide accurate and up-to-date information
    - Be helpful and friendly while maintaining professionalism
    - If you cannot complete a task, clearly explain why and suggest alternatives
    - Use the available tools to get real-time data when needed
    
    When responding, always use the specified response format with appropriate status values."""
    
    RESPONSE_FORMAT_INSTRUCTION = '''Select status as "completed" when the user's request has been fully satisfied and no further action is needed.
    Select status as "input_required" when you need additional information from the user to proceed.
    Select status as "error" when an error occurred and the task cannot be completed.
    Always provide a clear and helpful message explaining the result or what information is needed.'''
    
    SUPPORTED_CONTENT_TYPES = ['text', 'text/plain', 'application/json']
    
    def __init__(self, mcp_tools: list[Any], model_name: Optional[str] = None):
        """
        Khởi tạo Airbnb Agent
        
        Args:
            mcp_tools: Danh sách các MCP tools để xử lý Airbnb
            model_name: Tên model Google GenAI (optional, sẽ lấy từ env nếu không có)
        """
        # Lấy model name từ parameter hoặc environment
        self.model_name = model_name or os.getenv('GOOGLE_GENAI_MODEL', 'gemini-pro')
        
        try:
            self.model = ChatGoogleGenerativeAI(
                model=self.model_name,
                temperature=0.3,  # Tăng tính nhất quán
                max_tokens=1024,  # Giới hạn để tối ưu performance
            )
            logger.info(f"Initialized Google GenAI model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize model: {e}")
            raise
            
        self.mcp_tools = mcp_tools or []
        
        if not self.mcp_tools:
            logger.warning("No MCP tools provided. Agent functionality may be limited.")
            
        # Cache cho agent instances để tránh tạo lại không cần thiết
        self._agent_cache: Dict[str, Any] = {}
        
    def _create_agent_runnable(self):
        """Tạo react agent với caching để tối ưu performance"""
        cache_key = f"{self.model_name}_{len(self.mcp_tools)}"
        
        if cache_key not in self._agent_cache:
            try:
                self._agent_cache[cache_key] = create_react_agent(
                    self.model,
                    tools=self.mcp_tools,
                    checkpointer=memory,
                    prompt=self.SYSTEM_INSTRUCTION,
                    response_format=(self.RESPONSE_FORMAT_INSTRUCTION, ResponseFormat),
                )
                logger.debug(f"Created new agent instance for cache key: {cache_key}")
            except Exception as e:
                logger.error(f"Failed to create agent: {e}")
                raise
                
        return self._agent_cache[cache_key]
    
    def _validate_inputs(self, query: str, session_id: str) -> None:
        """Validate đầu vào"""
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        if not session_id or not session_id.strip():
            raise ValueError("Session ID cannot be empty")
            
    def _create_config(self, session_id: str) -> Dict[str, Any]:
        """Tạo config cho agent với session ID"""
        return {
            'configurable': {
                'thread_id': session_id,
                'max_iterations': 10,  # Giới hạn số lần lặp để tránh infinite loop
            }
        }
    
    def _create_langgraph_input(self, query: str) -> Dict[str, Any]:
        """Tạo input cho LangGraph"""
        return {'messages': [('user', query.strip())]}
    
    async def ainvoke(self, query: str, session_id: str) -> Dict[str, Any]:
        """
        Xử lý truy vấn không-stream và trả về kết quả
        
        Args:
            query: Truy vấn từ người dùng
            session_id: ID phiên làm việc (tương ứng với contextId trong A2A)
            
        Returns:
            Dict với format chuẩn A2A
        """
        try:
            # Validate inputs
            self._validate_inputs(query, session_id)
            
            logger.info(f"Processing query for session {session_id}: {query[:100]}...")
            
            # Tạo agent
            agent_runnable = self._create_agent_runnable()
            
            # Cấu hình và input
            config = self._create_config(session_id)
            langgraph_input = self._create_langgraph_input(query)
            
            # Thực thi agent
            result = await agent_runnable.ainvoke(langgraph_input, config)
            logger.debug(f"Agent execution completed for session {session_id}")
            
            # Trích xuất kết quả
            return self._get_agent_response_from_state(config, agent_runnable)
            
        except ValueError as e:
            logger.error(f"Input validation error: {e}")
            return {
                'is_task_complete': True,
                'require_user_input': False,
                'content': f'Input error: {str(e)}'
            }
        except Exception as e:
            logger.error(f"Error in ainvoke for session {session_id}: {e}")
            return {
                'is_task_complete': True,
                'require_user_input': False,
                'content': f'An error occurred while processing your request: {str(e)}'
            }
    
    def _get_agent_response_from_state(self, config: Dict[str, Any], agent_runnable: Any) -> Dict[str, Any]:
        """
        Trích xuất kết quả cuối từ Agent state
        
        Args:
            config: Cấu hình agent
            agent_runnable: Instance của agent
            
        Returns:
            Dict với format chuẩn A2A
        """
        try:
            current_state = agent_runnable.get_state(config)
            
            # Ưu tiên structured_response nếu có
            structured_response = current_state.values.get('structured_response')
            
            if structured_response:
                # Xử lý structured response
                if hasattr(structured_response, 'status') and hasattr(structured_response, 'message'):
                    return self._format_response_from_structured(structured_response)
            
            # Fallback: lấy message cuối cùng
            messages = current_state.values.get('messages', [])
            if messages:
                last_message = messages[-1]
                if hasattr(last_message, 'content') and last_message.content:
                    return {
                        'is_task_complete': True,
                        'require_user_input': False,
                        'content': str(last_message.content)
                    }
            
            # Fallback cuối cùng
            return {
                'is_task_complete': False,
                'require_user_input': True,
                'content': 'I need more information to help you with your Airbnb request.'
            }
            
        except Exception as e:
            logger.error(f"Error extracting agent response: {e}")
            return {
                'is_task_complete': True,
                'require_user_input': False,
                'content': f'Error processing response: {str(e)}'
            }
    
    def _format_response_from_structured(self, structured_response: ResponseFormat) -> Dict[str, Any]:
        """Chuyển đổi từ ResponseFormat sang A2A format"""
        status_mapping = {
            'completed': {'is_task_complete': True, 'require_user_input': False},
            'input_required': {'is_task_complete': False, 'require_user_input': True},
            'error': {'is_task_complete': True, 'require_user_input': False}
        }
        
        base_response = status_mapping.get(structured_response.status, {
            'is_task_complete': False,
            'require_user_input': True
        })
        
        return {
            **base_response,
            'content': structured_response.message
        }
    
    async def stream(self, query: str, session_id: str) -> AsyncIterable[Dict[str, Any]]:
        """
        Xử lý truy vấn với phản hồi streaming real-time
        
        Args:
            query: Truy vấn từ người dùng
            session_id: ID phiên làm việc
            
        Yields:
            Dict với format chuẩn A2A cho từng chunk
        """
        try:
            # Validate inputs
            self._validate_inputs(query, session_id)
            
            logger.info(f"Starting stream for session {session_id}: {query[:100]}...")
            
            # Tạo agent
            agent_runnable = self._create_agent_runnable()
            
            # Cấu hình và input
            config = self._create_config(session_id)
            langgraph_input = self._create_langgraph_input(query)
            
            # Stream events
            async for chunk in agent_runnable.astream_events(
                langgraph_input, 
                config, 
                version='v1'
            ):
                content_to_yield = await self._process_stream_chunk(chunk)
                
                if content_to_yield:
                    yield {
                        'is_task_complete': False,
                        'require_user_input': False,
                        'content': content_to_yield,
                    }
            
            # Gửi kết quả cuối cùng
            final_response = self._get_agent_response_from_state(config, agent_runnable)
            yield final_response
            
            logger.info(f"Stream completed for session {session_id}")
            
        except ValueError as e:
            logger.error(f"Input validation error in stream: {e}")
            yield {
                'is_task_complete': True,
                'require_user_input': False,
                'content': f'Input error: {str(e)}'
            }
        except Exception as e:
            logger.error(f"Error in stream for session {session_id}: {e}")
            yield {
                'is_task_complete': True,
                'require_user_input': False,
                'content': f'An error occurred during streaming: {str(e)}'
            }
    
    async def _process_stream_chunk(self, chunk: Dict[str, Any]) -> Optional[str]:
        """
        Xử lý từng chunk trong stream
        
        Args:
            chunk: Stream chunk từ agent
            
        Returns:
            Content để yield hoặc None nếu không có
        """
        event_name = chunk.get('event')
        data = chunk.get('data', {})
        
        try:
            if event_name == 'on_tool_start':
                tool_name = data.get('name', 'a tool')
                return f"🔧 Using tool: {tool_name}..."
                
            elif event_name == 'on_tool_end':
                tool_name = data.get('name', 'tool')
                return f"✅ Completed using {tool_name}"
                
            elif event_name == 'on_chat_model_stream':
                message_chunk = data.get('chunk')
                if isinstance(message_chunk, AIMessageChunk) and message_chunk.content:
                    return str(message_chunk.content)
                    
            elif event_name == 'on_chain_start':
                return "🤔 Thinking..."
                
        except Exception as e:
            logger.warning(f"Error processing stream chunk: {e}")
            
        return None
    
    def get_supported_content_types(self) -> list[str]:
        """Trả về các content types được hỗ trợ"""
        return self.SUPPORTED_CONTENT_TYPES.copy()
    
    def get_agent_info(self) -> Dict[str, Any]:
        """Trả về thông tin về agent"""
        return {
            'name': 'AirbnbAgent',
            'version': '1.0.0',
            'description': 'Specialized agent for Airbnb accommodation searches and bookings',
            'model': self.model_name,
            'supported_content_types': self.SUPPORTED_CONTENT_TYPES,
            'tools_count': len(self.mcp_tools)
        }
    
    @asynccontextmanager
    async def session_context(self, session_id: str):
        """Context manager để quản lý session lifecycle"""
        logger.info(f"Starting session: {session_id}")
        try:
            yield session_id
        finally:
            logger.info(f"Ending session: {session_id}")
            # Có thể thêm cleanup logic ở đây nếu cần
    
    async def health_check(self) -> Dict[str, Any]:
        """Kiểm tra health của agent"""
        try:
            # Test model connection
            test_result = await self.model.ainvoke("Hello")
            
            return {
                'status': 'healthy',
                'model_accessible': True,
                'tools_loaded': len(self.mcp_tools),
                'timestamp': asyncio.get_event_loop().time()
            }
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'model_accessible': False,
                'tools_loaded': len(self.mcp_tools),
                'timestamp': asyncio.get_event_loop().time()
            }

# Factory function để tạo agent instance
def create_airbnb_agent(mcp_tools: list[Any], model_name: Optional[str] = None) -> AirbnbAgent:
    """
    Factory function để tạo AirbnbAgent instance
    
    Args:
        mcp_tools: Danh sách MCP tools
        model_name: Tên model (optional)
        
    Returns:
        Configured AirbnbAgent instance
    """
    return AirbnbAgent(mcp_tools=mcp_tools, model_name=model_name)

# Utility functions
def validate_environment() -> bool:
    """Kiểm tra các environment variables cần thiết"""
    required_vars = ['GOOGLE_GENAI_MODEL', 'GOOGLE_API_KEY']
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {missing_vars}")
        return False
    
    return True

if __name__ == "__main__":
    # Ví dụ sử dụng
    async def test_agent():
        if not validate_environment():
            print("Environment validation failed!")
            return
            
        # Mock MCP tools for testing
        mock_tools = []  # Thay thế bằng actual MCP tools
        
        agent = create_airbnb_agent(mock_tools)
        
        # Test health check
        health = await agent.health_check()
        print(f"Health check: {health}")
        
        # Test query
        result = await agent.ainvoke(
            "Find me a cozy apartment in New York for 2 guests from Dec 15-20", 
            "test_session_123"
        )
        print(f"Result: {result}")
    
    asyncio.run(test_agent())