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
import json

# Import SerpAPI weather service
from .serpapi_weather_service import SerpAPIWeatherService, create_serpapi_weather_service

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Khởi tạo memory saver global
memory = MemorySaver()

class ResponseFormat(BaseModel):
    """Format chuẩn cho phản hồi A2A Weather Agent"""
    status: Literal['input_required', 'completed', 'error'] = 'input_required'
    message: str
    
    class Config:
        json_encoders = {
            # Đảm bảo JSON serialization hoạt động tốt
        }

class WeatherAgent:
    """
    Agent chuyên xử lý các truy vấn liên quan đến thời tiết
    Tương thích với giao thức A2A và sử dụng SerpAPI cho thông tin thời tiết toàn cầu
    Hỗ trợ Việt Nam và các quốc gia khác
    """
    
    SYSTEM_INSTRUCTION = """You are a specialized weather assistant that helps users get accurate weather information for any location worldwide, with special support for Vietnam.
    
    Your capabilities include:
    - Providing current weather conditions for any location globally (including Vietnam, US, Europe, Asia, etc.)
    - Giving detailed weather forecasts (hourly and daily)
    - Explaining weather phenomena and conditions
    - Providing weather alerts and warnings
    - Helping users understand weather data and terminology
    - Suggesting weather-appropriate activities and clothing
    - Supporting both Vietnamese and English queries
    
    Guidelines:
    - Always ask for location if not provided (city, country or coordinates)
    - Use SerpAPI through available tools for accurate global weather data
    - Provide clear, user-friendly explanations of weather conditions
    - Include relevant details like temperature, humidity, wind speed, precipitation
    - Mention any weather warnings or advisories
    - Support Vietnamese locations like Hà Nội, TP.HCM, Đà Nẵng, Nha Trang, Đà Lạt, etc.
    - Always provide temperature in both Celsius and Fahrenheit when possible
    - Respond in the same language as the user's query (Vietnamese or English)
    
    Important notes:
    - Weather data is available globally through SerpAPI
    - Vietnam locations are fully supported with Vietnamese names
    - Be specific about time ranges for forecasts
    - Explain weather terminology that might be unclear to users
    
    When responding, always use the specified response format with appropriate status values."""
    
    RESPONSE_FORMAT_INSTRUCTION = '''Select status as "completed" when you have provided the weather information requested and no further action is needed.
    Select status as "input_required" when you need additional information like location, specific dates, or clarification.
    Select status as "error" when an error occurred, location is invalid, or weather data is unavailable.
    Always provide a clear and helpful message explaining the weather information or what additional details are needed.'''
    
    SUPPORTED_CONTENT_TYPES = ['text', 'text/plain', 'application/json']
    
    def __init__(self, mcp_tools: list[Any], model_name: Optional[str] = None):
        """
        Khởi tạo Weather Agent
        
        Args:
            mcp_tools: Danh sách các MCP tools để xử lý weather data
            model_name: Tên model Google GenAI (optional, default: gemini-2.0-flash-exp)
        """
        # Sử dụng gemini-2.0-flash-exp cho tốc độ và chi phí tối ưu
        self.model_name = model_name or os.getenv('GOOGLE_GENAI_MODEL', 'gemini-2.0-flash-exp')
        
        try:
            self.model = ChatGoogleGenerativeAI(
                model=self.model_name,
                temperature=0.1,  # Thấp để đảm bảo độ chính xác thông tin thời tiết
                max_tokens=1024,  # Đủ cho thông tin thời tiết chi tiết
            )
            logger.info(f"Initialized Google GenAI model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize model: {e}")
            raise
            
        self.mcp_tools = mcp_tools or []
        
        if not self.mcp_tools:
            logger.warning("No MCP tools provided. Weather functionality may be limited.")
        
        # Initialize SerpAPI weather service
        try:
            self.weather_service = create_serpapi_weather_service()
            logger.info("SerpAPI Weather Service initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize SerpAPI Weather Service: {e}")
            self.weather_service = None
            
        # Cache cho agent instances
        self._agent_cache: Dict[str, Any] = {}
        
        # Weather-specific configurations - now global
        self.supported_regions = ['Global', 'Worldwide', 'Vietnam', 'US', 'Europe', 'Asia']
        self.weather_data_source = 'SerpAPI (Global)'
        
    def _create_agent_runnable(self):
        """Tạo react agent với caching để tối ưu performance"""
        cache_key = f"{self.model_name}_{len(self.mcp_tools)}_weather_serpapi"
        
        if cache_key not in self._agent_cache:
            try:
                self._agent_cache[cache_key] = create_react_agent(
                    self.model,
                    tools=self.mcp_tools,
                    checkpointer=memory,
                    prompt=self.SYSTEM_INSTRUCTION,
                    response_format=(self.RESPONSE_FORMAT_INSTRUCTION, ResponseFormat),
                )
                logger.debug(f"Created new weather agent instance for cache key: {cache_key}")
            except Exception as e:
                logger.error(f"Failed to create weather agent: {e}")
                raise
                
        return self._agent_cache[cache_key]
    
    def _validate_inputs(self, query: str, session_id: str) -> None:
        """Validate đầu vào"""
        if not query or not query.strip():
            raise ValueError("Weather query cannot be empty")
        if not session_id or not session_id.strip():
            raise ValueError("Session ID cannot be empty")
            
    def _create_config(self, session_id: str) -> Dict[str, Any]:
        """Tạo config cho agent với session ID"""
        return {
            'configurable': {
                'thread_id': session_id,
                'max_iterations': 8,  # Giới hạn phù hợp cho weather queries
            }
        }
    
    def _create_langgraph_input(self, query: str) -> Dict[str, Any]:
        """Tạo input cho LangGraph với weather context"""
        # Enhance query with weather context nếu cần
        enhanced_query = self._enhance_weather_query(query)
        return {'messages': [('user', enhanced_query.strip())]}
    
    def _enhance_weather_query(self, query: str) -> str:
        """Enhance query với weather-specific context"""
        # Thêm context về location requirements nếu query không rõ ràng
        weather_keywords = ['weather', 'temperature', 'rain', 'snow', 'forecast', 'climate', 'thời tiết', 'nhiệt độ', 'mưa', 'tuyết', 'dự báo']
        
        if any(keyword in query.lower() for keyword in weather_keywords):
            if not any(indicator in query.lower() for indicator in ['in ', 'at ', 'for ', '@', 'ở ', 'tại ', 'cho ']):
                # Query có weather keyword nhưng không có location indicator
                if any(char in query for char in ['à', 'á', 'ạ', 'ả', 'ã', 'ă', 'ắ', 'ằ', 'ẳ', 'ẵ', 'ặ', 'â', 'ấ', 'ầ', 'ẩ', 'ẫ', 'ậ', 'đ', 'è', 'é', 'ẹ', 'ẻ', 'ẽ', 'ê', 'ế', 'ề', 'ể', 'ễ', 'ệ', 'ì', 'í', 'ị', 'ỉ', 'ĩ', 'ò', 'ó', 'ọ', 'ỏ', 'õ', 'ô', 'ố', 'ồ', 'ổ', 'ỗ', 'ộ', 'ơ', 'ớ', 'ờ', 'ở', 'ỡ', 'ợ', 'ù', 'ú', 'ụ', 'ủ', 'ũ', 'ư', 'ứ', 'ừ', 'ử', 'ữ', 'ự', 'ỳ', 'ý', 'ỵ', 'ỷ', 'ỹ']):
                    return f"{query} (Lưu ý: Vui lòng chỉ rõ địa điểm nếu hỏi về thời tiết cụ thể)"
                else:
                    return f"{query} (Note: Please specify location if asking about specific place weather)"
        
        return query
    
    async def ainvoke(self, query: str, session_id: str) -> Dict[str, Any]:
        """
        Xử lý truy vấn thời tiết không-stream và trả về kết quả
        
        Args:
            query: Truy vấn thời tiết từ người dùng
            session_id: ID phiên làm việc
            
        Returns:
            Dict với format chuẩn A2A
        """
        try:
            # Validate inputs
            self._validate_inputs(query, session_id)
            
            logger.info(f"Processing weather query for session {session_id}: {query[:100]}...")
            
            # Try to get weather directly from SerpAPI service first
            if self.weather_service:
                try:
                    weather_result = await self.weather_service.search_weather(query)
                    if 'error' not in weather_result:
                        # Successfully got weather from SerpAPI
                        return self._format_serpapi_weather_response(weather_result, query)
                except Exception as e:
                    logger.warning(f"SerpAPI service failed, falling back to agent: {e}")
            
            # Fallback to agent-based processing
            agent_runnable = self._create_agent_runnable()
            
            # Cấu hình và input
            config = self._create_config(session_id)
            langgraph_input = self._create_langgraph_input(query)
            
            # Thực thi agent
            result = await agent_runnable.ainvoke(langgraph_input, config)
            logger.debug(f"Weather agent execution completed for session {session_id}")
            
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
            logger.error(f"Error in weather ainvoke for session {session_id}: {e}")
            return {
                'is_task_complete': True,
                'require_user_input': False,
                'content': f'Weather service error: {str(e)}'
            }
    
    def _format_serpapi_weather_response(self, weather_result: Dict[str, Any], original_query: str) -> Dict[str, Any]:
        """Format response từ SerpAPI weather service"""
        try:
            location = weather_result.get('location', 'Unknown location')
            current_weather = weather_result.get('current_weather', {})
            forecast = weather_result.get('forecast', [])
            
            # Build response message
            response_parts = []
            
            # Current weather
            if current_weather:
                temp_c = current_weather.get('current_temp')
                temp_f = current_weather.get('current_temp_f')
                condition = current_weather.get('condition', 'Unknown')
                humidity = current_weather.get('humidity')
                wind_speed = current_weather.get('wind_speed')
                
                response_parts.append(f"🌤️ **Thời tiết hiện tại tại {location}:**")
                if temp_c is not None:
                    response_parts.append(f"• Nhiệt độ: {temp_c}°C / {temp_f}°F")
                if condition:
                    response_parts.append(f"• Điều kiện: {condition}")
                if humidity is not None:
                    response_parts.append(f"• Độ ẩm: {humidity}%")
                if wind_speed is not None:
                    response_parts.append(f"• Gió: {wind_speed} km/h")
            
            # Forecast
            if forecast:
                response_parts.append(f"\n📅 **Dự báo thời tiết {len(forecast)} ngày tới:**")
                for day_forecast in forecast[:5]:  # Show first 5 days
                    date = day_forecast.get('date', 'Unknown')
                    high_temp = day_forecast.get('high_temp')
                    low_temp = day_forecast.get('low_temp')
                    condition = day_forecast.get('condition', 'Unknown')
                    
                    forecast_line = f"• {date}: "
                    if high_temp is not None and low_temp is not None:
                        forecast_line += f"{low_temp}°C - {high_temp}°C"
                    if condition:
                        forecast_line += f", {condition}"
                    response_parts.append(forecast_line)
            
            # Add source information
            response_parts.append(f"\nℹ️ *Dữ liệu từ SerpAPI - Hỗ trợ toàn cầu bao gồm Việt Nam*")
            
            response_message = '\n'.join(response_parts)
            
            return {
                'is_task_complete': True,
                'require_user_input': False,
                'content': response_message
            }
            
        except Exception as e:
            logger.error(f"Error formatting SerpAPI weather response: {e}")
            return {
                'is_task_complete': True,
                'require_user_input': False,
                'content': f'Có lỗi xảy ra khi xử lý thông tin thời tiết: {str(e)}'
            }
    
    def _get_agent_response_from_state(self, config: Dict[str, Any], agent_runnable: Any) -> Dict[str, Any]:
        """
        Trích xuất kết quả cuối từ Weather Agent state
        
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
            
            # Fallback cuối cùng cho weather queries - now global
            return {
                'is_task_complete': False,
                'require_user_input': True,
                'content': 'Tôi cần thêm thông tin để cung cấp dữ liệu thời tiết. Vui lòng chỉ rõ địa điểm (thành phố, quốc gia). Tôi hỗ trợ toàn cầu bao gồm Việt Nam!'
            }
            
        except Exception as e:
            logger.error(f"Error extracting weather agent response: {e}")
            return {
                'is_task_complete': True,
                'require_user_input': False,
                'content': f'Có lỗi xảy ra khi xử lý phản hồi thời tiết: {str(e)}'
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
        Xử lý truy vấn thời tiết với phản hồi streaming real-time
        
        Args:
            query: Truy vấn thời tiết từ người dùng
            session_id: ID phiên làm việc
            
        Yields:
            Dict với format chuẩn A2A cho từng chunk
        """
        try:
            # Validate inputs
            self._validate_inputs(query, session_id)
            
            logger.info(f"Starting weather stream for session {session_id}: {query[:100]}...")
            
            # Try SerpAPI service first for immediate response
            if self.weather_service:
                try:
                    weather_result = await self.weather_service.search_weather(query)
                    if 'error' not in weather_result:
                        # Send immediate weather data
                        formatted_response = self._format_serpapi_weather_response(weather_result, query)
                        yield formatted_response
                        return
                except Exception as e:
                    logger.warning(f"SerpAPI service failed in stream, falling back to agent: {e}")
            
            # Fallback to agent-based streaming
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
                content_to_yield = await self._process_weather_stream_chunk(chunk)
                
                if content_to_yield:
                    yield {
                        'is_task_complete': False,
                        'require_user_input': False,
                        'content': content_to_yield,
                    }
            
            # Gửi kết quả cuối cùng
            final_response = self._get_agent_response_from_state(config, agent_runnable)
            yield final_response
            
            logger.info(f"Weather stream completed for session {session_id}")
            
        except ValueError as e:
            logger.error(f"Input validation error in weather stream: {e}")
            yield {
                'is_task_complete': True,
                'require_user_input': False,
                'content': f'Input error: {str(e)}'
            }
        except Exception as e:
            logger.error(f"Error in weather stream for session {session_id}: {e}")
            yield {
                'is_task_complete': True,
                'require_user_input': False,
                'content': f'Weather service error during streaming: {str(e)}'
            }
    
    async def _process_weather_stream_chunk(self, chunk: Dict[str, Any]) -> Optional[str]:
        """
        Xử lý từng chunk trong weather stream với weather-specific processing
        
        Args:
            chunk: Stream chunk từ agent
            
        Returns:
            Content để yield hoặc None nếu không có
        """
        event_name = chunk.get('event')
        data = chunk.get('data', {})
        
        try:
            if event_name == 'on_tool_start':
                tool_name = data.get('name', 'weather tool')
                if 'weather' in tool_name.lower():
                    return f"🌤️ Đang lấy dữ liệu thời tiết từ {self.weather_data_source}..."
                return f"🔧 Đang sử dụng tool: {tool_name}..."
                
            elif event_name == 'on_tool_end':
                tool_name = data.get('name', 'tool')
                if 'weather' in tool_name.lower():
                    return f"✅ Đã lấy dữ liệu thời tiết thành công"
                return f"✅ Hoàn thành sử dụng {tool_name}"
                
            elif event_name == 'on_chat_model_stream':
                message_chunk = data.get('chunk')
                if isinstance(message_chunk, AIMessageChunk) and message_chunk.content:
                    return str(message_chunk.content)
                    
            elif event_name == 'on_chain_start':
                return "🌦️ Đang phân tích yêu cầu thời tiết..."
                
        except Exception as e:
            logger.warning(f"Error processing weather stream chunk: {e}")
            
        return None
    
    def get_supported_content_types(self) -> list[str]:
        """Trả về các content types được hỗ trợ"""
        return self.SUPPORTED_CONTENT_TYPES.copy()
    
    def get_supported_regions(self) -> list[str]:
        """Trả về các regions được hỗ trợ - now global"""
        return self.supported_regions.copy()
    
    def get_agent_info(self) -> Dict[str, Any]:
        """Trả về thông tin về weather agent"""
        return {
            'name': 'WeatherAgent',
            'version': '2.0.0',
            'description': 'Specialized agent for global weather information and forecasts using SerpAPI',
            'model': self.model_name,
            'data_source': self.weather_data_source,
            'supported_content_types': self.SUPPORTED_CONTENT_TYPES,
            'supported_regions': self.supported_regions,
            'tools_count': len(self.mcp_tools),
            'serpapi_service': self.weather_service is not None,
            'capabilities': [
                'global_weather',
                'vietnam_weather',
                'weather_forecast',
                'weather_alerts',
                'weather_explanations',
                'multilingual_support'
            ]
        }
    
    @asynccontextmanager
    async def session_context(self, session_id: str):
        """Context manager để quản lý weather session lifecycle"""
        logger.info(f"Starting weather session: {session_id}")
        try:
            yield session_id
        finally:
            logger.info(f"Ending weather session: {session_id}")
    
    async def health_check(self) -> Dict[str, Any]:
        """Kiểm tra health của weather agent"""
        try:
            # Test model connection
            test_result = await self.model.ainvoke("Hello")
            
            # Test weather tools availability
            weather_tools_available = any('weather' in str(tool).lower() for tool in self.mcp_tools)
            
            # Test SerpAPI service
            serpapi_status = 'healthy' if self.weather_service else 'unavailable'
            
            return {
                'status': 'healthy',
                'model_accessible': True,
                'weather_tools_available': weather_tools_available,
                'serpapi_service_status': serpapi_status,
                'tools_loaded': len(self.mcp_tools),
                'data_source': self.weather_data_source,
                'supported_regions': len(self.supported_regions),
                'global_coverage': True,
                'vietnam_support': True,
                'timestamp': asyncio.get_event_loop().time()
            }
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'model_accessible': False,
                'weather_tools_available': False,
                'serpapi_service_status': 'error',
                'tools_loaded': len(self.mcp_tools),
                'timestamp': asyncio.get_event_loop().time()
            }

# Factory function để tạo weather agent instance
def create_weather_agent(mcp_tools: list[Any], model_name: Optional[str] = None) -> WeatherAgent:
    """
    Factory function để tạo WeatherAgent instance
    
    Args:
        mcp_tools: Danh sách MCP tools
        model_name: Tên model (optional, default: gemini-2.0-flash-exp)
        
    Returns:
        Configured WeatherAgent instance
    """
    return WeatherAgent(mcp_tools=mcp_tools, model_name=model_name)

# Utility functions
def validate_environment() -> bool:
    """Kiểm tra các environment variables cần thiết"""
    required_vars = ['GOOGLE_API_KEY']
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {missing_vars}")
        return False
    
    # Check for SerpAPI key (optional but recommended)
    if not os.getenv('SERPAPI_KEY'):
        logger.warning("SERPAPI_KEY not set. Weather functionality may be limited.")
    
    return True

def validate_location_format(location: str) -> bool:
    """Validate format của location cho global weather queries"""
    if not location:
        return False
    
    # Basic validation cho global locations
    # Có thể enhance thêm với regex patterns
    return len(location.strip()) > 2

if __name__ == "__main__":
    # Ví dụ sử dụng
    async def test_weather_agent():
        if not validate_environment():
            print("Environment validation failed!")
            return
            
        # Mock MCP tools for testing
        mock_tools = []  # Thay thế bằng actual weather MCP tools
        
        agent = create_weather_agent(mock_tools)
        
        # Test health check
        health = await agent.health_check()
        print(f"Weather agent health check: {health}")
        
        # Test weather query for Vietnam
        result = await agent.ainvoke(
            "Thời tiết Hà Nội hôm nay như thế nào?", 
            "test_weather_session_123"
        )
        print(f"Weather result: {result}")
    
    asyncio.run(test_weather_agent())