"""
Host Agent Main Module
Điểm khởi chạy chính cho hệ thống Host Agent với giao diện Gradio
"""

import asyncio
import logging
import os
import traceback
from collections.abc import AsyncIterator
from typing import List, Optional, Dict, Any
from datetime import datetime
from contextlib import asynccontextmanager
from pprint import pformat

import gradio as gr
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# Import routing agent
from .routing_agent import _get_initialized_routing_agent_sync, create_routing_agent

import sys
# Ensure stdout/stderr use UTF-8 (fix Windows console encoding issues)
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('host_agent.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

# Configuration constants
APP_NAME = 'routing_app'
DEFAULT_USER_ID = 'default_user'
DEFAULT_SESSION_ID = 'default_session'
DEFAULT_SERVER_PORT = 8083
DEFAULT_SERVER_HOST = '0.0.0.0'

# Remote agents configuration
REMOTE_AGENT_ADDRESSES = [
    os.getenv('WEATHER_AGENT_URL', 'http://localhost:8001'),
    os.getenv('AIRBNB_AGENT_URL', 'http://localhost:8002'),
]

class HostAgentApp:
    """
    Main application class cho Host Agent với các tối ưu hóa:
    - Advanced session management
    - Error handling và recovery
    - Performance monitoring
    - Resource management
    """
    
    def __init__(
        self,
        app_name: str = APP_NAME,
        remote_agent_addresses: List[str] = None,
        server_port: int = DEFAULT_SERVER_PORT,
        server_host: str = DEFAULT_SERVER_HOST,
        enable_queue: bool = True,
        max_concurrent_sessions: int = 100
    ):
        """
        Khởi tạo Host Agent Application
        
        Args:
            app_name: Tên ứng dụng
            remote_agent_addresses: Danh sách địa chỉ remote agents
            server_port: Port server Gradio
            server_host: Host server Gradio
            enable_queue: Bật queue cho Gradio
            max_concurrent_sessions: Số session đồng thời tối đa
        """
        self.app_name = app_name
        self.remote_agent_addresses = remote_agent_addresses or REMOTE_AGENT_ADDRESSES
        self.server_port = server_port
        self.server_host = server_host
        self.enable_queue = enable_queue
        self.max_concurrent_sessions = max_concurrent_sessions
        
        # Components
        self.session_service = None
        self.routing_agent_runner = None
        self.routing_agent = None
        self.demo = None
        
        # Monitoring
        self.app_stats = {
            'start_time': datetime.now(),
            'total_messages': 0,
            'successful_responses': 0,
            'failed_responses': 0,
            'active_sessions': 0,
            'total_sessions_created': 0
        }
        
        # Session management
        self.active_sessions = {}
        self.session_semaphore = asyncio.Semaphore(max_concurrent_sessions)
        
        logger.info(f"HostAgentApp initialized with {len(self.remote_agent_addresses)} remote agents")
    
    async def initialize(self):
        """Khởi tạo các components của application"""
        try:
            logger.info("Initializing Host Agent components...")
            
            # Khởi tạo session service
            self.session_service = InMemorySessionService()
            
            # Khởi tạo routing agent
            logger.info("Creating routing agent...")
            self.routing_agent = await create_routing_agent(
                self.remote_agent_addresses,
                max_concurrent_tasks=10
            )
            
            # Tạo ADK agent
            adk_agent = self.routing_agent.create_agent()
            
            # Khởi tạo runner
            self.routing_agent_runner = Runner(
                agent=adk_agent,
                app_name=self.app_name,
                session_service=self.session_service,
            )
            
            logger.info("Host Agent initialization completed successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Host Agent: {e}")
            logger.error(traceback.format_exc())
            raise
    
    async def create_default_session(self):
        """Tạo session mặc định"""
        try:
            await self.session_service.create_session(
                app_name=self.app_name,
                user_id=DEFAULT_USER_ID,
                session_id=DEFAULT_SESSION_ID
            )
            
            # Track session
            self.active_sessions[DEFAULT_SESSION_ID] = {
                'user_id': DEFAULT_USER_ID,
                'created_at': datetime.now(),
                'last_activity': datetime.now(),
                'message_count': 0
            }
            
            self.app_stats['total_sessions_created'] += 1
            self.app_stats['active_sessions'] += 1
            
            logger.info(f"Created default session: {DEFAULT_SESSION_ID}")
            
        except Exception as e:
            logger.error(f"Failed to create default session: {e}")
            raise
    
    async def get_response_from_agent(
        self, 
        message: str, 
        history: List[gr.ChatMessage]
    ) -> AsyncIterator[gr.ChatMessage]:
        """
        Xử lý message từ user và trả về response từ agent
        
        Args:
            message: Message từ user
            history: Lịch sử chat
            
        Yields:
            gr.ChatMessage: Chat messages để hiển thị
        """
        async with self.session_semaphore:
            start_time = datetime.now()
            session_id = DEFAULT_SESSION_ID
            
            try:
                # Update stats
                self.app_stats['total_messages'] += 1
                self._update_session_activity(session_id)
                
                logger.info(f"Processing message: {message[:100]}...")
                
                # Validate message
                if not message or not message.strip():
                    yield gr.ChatMessage(
                        role="assistant",
                        content="Xin lỗi, tôi không nhận được tin nhắn của bạn. Vui lòng thử lại.",
                        metadata={"timestamp": datetime.now().isoformat()}
                    )
                    return
                
                # Run agent với error handling
                
                user_part = types.Part(text=message)
                user_content = types.Content(role="user", parts=[user_part])
                
                event_iterator = self.routing_agent_runner.run_async(
                    user_id=DEFAULT_USER_ID,
                    session_id=session_id,
                    new_message=user_content
                )
                
                # Theo dõi response state
                response_parts = []
                function_calls = []
                has_response = False
                
                async for event in event_iterator:
                    try:
                        # Xử lý các loại event khác nhau
                        if event.content and event.content.parts:
                            for part in event.content.parts:
                                # Function call - agent đang gọi tool
                                if hasattr(part, 'function_call') and part.function_call:
                                    function_call_info = self._format_function_call(part.function_call)
                                    function_calls.append(function_call_info)
                                    
                                    yield gr.ChatMessage(
                                        role="assistant",
                                        content=f"🔧 **Đang xử lý**: {function_call_info}",
                                        metadata={
                                            "type": "function_call",
                                            "timestamp": datetime.now().isoformat()
                                        }
                                    )
                                
                                # Function response - kết quả từ tool
                                elif hasattr(part, 'function_response') and part.function_response:
                                    response_info = self._format_function_response(part.function_response)
                                    
                                    yield gr.ChatMessage(
                                        role="assistant", 
                                        content=f"✅ **Đã hoàn thành**: {response_info}",
                                        metadata={
                                            "type": "function_response",
                                            "timestamp": datetime.now().isoformat()
                                        }
                                    )
                                
                                # Text response
                                elif hasattr(part, 'text') and part.text:
                                    response_parts.append(part.text)
                        
                        # Final response - kết thúc conversation
                        if event.is_final_response():
                            has_response = True
                            final_content = ' '.join(response_parts) if response_parts else None
                            
                            if final_content:
                                # Format final response
                                formatted_response = self._format_final_response(
                                    final_content, 
                                    function_calls,
                                    start_time
                                )
                                
                                yield gr.ChatMessage(
                                    role="assistant",
                                    content=formatted_response,
                                    metadata={
                                        "type": "final_response",
                                        "timestamp": datetime.now().isoformat(),
                                        "processing_time": (datetime.now() - start_time).total_seconds()
                                    }
                                )
                            else:
                                yield gr.ChatMessage(
                                    role="assistant",
                                    content="✅ Đã xử lý xong yêu cầu của bạn.",
                                    metadata={
                                        "type": "completion",
                                        "timestamp": datetime.now().isoformat()
                                    }
                                )
                    
                    except Exception as event_error:
                        logger.error(f"Error processing event: {event_error}")
                        continue
                
                # Nếu không có response, gửi fallback
                if not has_response and not response_parts:
                    yield gr.ChatMessage(
                        role="assistant",
                        content="Xin lỗi, tôi không thể xử lý yêu cầu của bạn lúc này. Vui lòng thử lại sau.",
                        metadata={
                            "type": "fallback",
                            "timestamp": datetime.now().isoformat()
                        }
                    )
                
                # Update success stats
                self.app_stats['successful_responses'] += 1
                logger.info(f"Successfully processed message in {(datetime.now() - start_time).total_seconds():.2f}s")
                
            except Exception as e:
                # Update failure stats
                self.app_stats['failed_responses'] += 1
                
                logger.error(f"Error in get_response_from_agent: {e}")
                logger.error(traceback.format_exc())
                
                # Send error message to user
                yield gr.ChatMessage(
                    role="assistant",
                    content=f"❌ **Đã xảy ra lỗi**: {str(e)}\n\n"
                           "Vui lòng thử lại sau hoặc liên hệ admin nếu lỗi vẫn tiếp tục.",
                    metadata={
                        "type": "error",
                        "timestamp": datetime.now().isoformat(),
                        "error": str(e)
                    }
                )
    
    def _format_function_call(self, function_call) -> str:
        """Format function call cho hiển thị"""
        try:
            name = getattr(function_call, 'name', 'unknown')
            args = getattr(function_call, 'args', {})
            
            if args:
                # Format args một cách readable
                args_str = ", ".join([f"{k}={v}" for k, v in args.items()])
                return f"{name}({args_str})"
            else:
                return f"{name}()"
        except Exception as e:
            logger.warning(f"Error formatting function call: {e}")
            return "Đang thực hiện tác vụ..."
    
    def _format_function_response(self, function_response) -> str:
        """Format function response cho hiển thị"""
        try:
            if hasattr(function_response, 'content'):
                content = str(function_response.content)[:100]
                return f"Nhận được kết quả: {content}..."
            else:
                return "Nhận được phản hồi từ tool"
        except Exception as e:
            logger.warning(f"Error formatting function response: {e}")
            return "Tác vụ đã hoàn thành"
    
    def _format_final_response(
        self, 
        content: str, 
        function_calls: List[str], 
        start_time: datetime
    ) -> str:
        """Format final response với metadata"""
        processing_time = (datetime.now() - start_time).total_seconds()
        
        formatted_response = content
        
        # Thêm thông tin processing nếu cần
        if processing_time > 2.0:  # Nếu mất > 2 giây
            formatted_response += f"\n\n⏱️ *Đã xử lý trong {processing_time:.1f} giây*"
        
        return formatted_response
    
    def _update_session_activity(self, session_id: str):
        """Cập nhật hoạt động của session"""
        if session_id in self.active_sessions:
            session_info = self.active_sessions[session_id]
            session_info['last_activity'] = datetime.now()
            session_info['message_count'] += 1
    
    def create_gradio_interface(self) -> gr.Blocks:
        """
        Tạo Gradio interface với design tối ưu
        
        Returns:
            gr.Blocks: Gradio interface
        """
        # Custom CSS cho UI đẹp hơn
        custom_css = """
        .gradio-container {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        
        .chat-message-assistant {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            border-radius: 15px;
            padding: 15px;
            margin: 10px 0;
        }
        
        .chat-message-user {
            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
            border-radius: 15px;
            padding: 15px;
            margin: 10px 0;
        }
        
        .header-info {
            text-align: center;
            padding: 20px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 15px;
            backdrop-filter: blur(10px);
            margin-bottom: 20px;
        }
        """
        
        with gr.Blocks(
            title="A2A Host Agent - AI Assistant",
            css=custom_css,
            theme=gr.themes.Soft()
        ) as demo:
            # Header section
            with gr.Row():
                with gr.Column():
                    gr.HTML("""
                    <div class="header-info">
                        <h1>🤖 A2A Host Agent</h1>
                        <p><strong>AI Assistant có thể giúp bạn:</strong></p>
                        <ul style="text-align: left; display: inline-block;">
                            <li>🌤️ Kiểm tra thời tiết (US locations)</li>
                            <li>🏠 Tìm chỗ ở Airbnb</li>
                            <li>📍 Tư vấn du lịch</li>
                            <li>🔄 Điều phối nhiều tác vụ</li>
                        </ul>
                    </div>
                    """)
            
            # Chat interface
            chat_interface = gr.ChatInterface(
                self.get_response_from_agent,
                title="💬 Trò chuyện với AI Assistant",
                description="Hỏi tôi về thời tiết, chỗ ở, hoặc bất cứ điều gì bạn cần!",
                examples=[
                    "Thời tiết hôm nay ở New York như thế nào?",
                    "Tìm homestay ở Đà Lạt cho tuần này",
                    "Tư vấn chỗ ở gần biển ở California",
                    "Weather forecast for Los Angeles this weekend"
                ],
                cache_examples=False
            )
            
            # Status section
            with gr.Accordion("📊 Thông tin hệ thống", open=False):
                status_display = gr.HTML()
                
                def update_status():
                    uptime = datetime.now() - self.app_stats['start_time']
                    success_rate = (
                        self.app_stats['successful_responses'] / 
                        max(1, self.app_stats['total_messages'])
                    ) * 100
                    
                    return f"""
                    <div style="background: rgba(255,255,255,0.1); padding: 15px; border-radius: 10px;">
                        <h3>🖥️ System Status</h3>
                        <p><strong>Uptime:</strong> {str(uptime).split('.')[0]}</p>
                        <p><strong>Total Messages:</strong> {self.app_stats['total_messages']}</p>
                        <p><strong>Success Rate:</strong> {success_rate:.1f}%</p>
                        <p><strong>Active Sessions:</strong> {len(self.active_sessions)}</p>
                        <p><strong>Remote Agents:</strong> {len(self.remote_agent_addresses)}</p>
                    </div>
                    """
                
                status_display.value = update_status()
                
                # Update status every 30 seconds
                gr.Timer(30.0, update_status, status_display)
        
        self.demo = demo
        return demo
    
    async def launch(self, **kwargs):
        """
        Launch Gradio app với error handling
        
        Args:
            **kwargs: Các tham số cho Gradio launch
        """
        try:
            # Merge default launch parameters
            launch_params = {
                'server_name': self.server_host,
                'server_port': self.server_port,
                'share': False,
                'debug': False,
                'quiet': False,
                'show_error': True,
                **kwargs
            }
            
            if self.enable_queue:
                self.demo.queue(
                    default_concurrency_limit=self.max_concurrent_sessions,
                    max_size=1000
                )
            
            logger.info(f"Launching Gradio app at http://{self.server_host}:{self.server_port}")
            
            # Launch app
            await self.demo.launch(**launch_params)
            
        except Exception as e:
            logger.error(f"Failed to launch Gradio app: {e}")
            raise
    
    async def shutdown(self):
        """Graceful shutdown"""
        logger.info("Shutting down Host Agent...")
        
        if self.routing_agent:
            await self.routing_agent.shutdown()
        
        if self.demo:
            self.demo.close()
        
        logger.info("Host Agent shutdown completed")


# Main functions
async def main():
    """Main async function"""
    app = HostAgentApp()
    
    try:
        # Initialize components
        await app.initialize()
        await app.create_default_session()
        
        # Create interface
        app.create_gradio_interface()
        
        # Launch app
        await app.launch()
        
    except KeyboardInterrupt:
        logger.info("Received keyboard interrupt")
    except Exception as e:
        logger.error(f"Application error: {e}")
        logger.error(traceback.format_exc())
    finally:
        await app.shutdown()

def main_sync():
    """Synchronous main function for compatibility"""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Application stopped by user")
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        raise

# Factory functions
def create_host_agent_app(**kwargs) -> HostAgentApp:
    """
    Factory function to create HostAgentApp
    
    Args:
        **kwargs: Configuration parameters
        
    Returns:
        HostAgentApp: Configured app instance
    """
    return HostAgentApp(**kwargs)

@asynccontextmanager
async def host_agent_context(**kwargs):
    """
    Context manager for HostAgentApp lifecycle
    
    Args:
        **kwargs: Configuration parameters
        
    Yields:
        HostAgentApp: Initialized app
    """
    app = HostAgentApp(**kwargs)
    try:
        await app.initialize()
        await app.create_default_session()
        yield app
    finally:
        await app.shutdown()

# Quick start function for development
def quick_start(
    port: int = DEFAULT_SERVER_PORT,
    host: str = DEFAULT_SERVER_HOST,
    debug: bool = False
):
    """
    Quick start function cho development
    
    Args:
        port: Server port
        host: Server host
        debug: Enable debug mode
    """
    logging.basicConfig(level=logging.DEBUG if debug else logging.INFO)
    
    app = HostAgentApp(
        server_port=port,
        server_host=host
    )
    
    async def _quick_main():
        await app.initialize()
        await app.create_default_session()
        app.create_gradio_interface()
        await app.launch(debug=debug)
    
    try:
        asyncio.run(_quick_main())
    except KeyboardInterrupt:
        logger.info("Quick start stopped")
    finally:
        asyncio.run(app.shutdown())

# Entry point
if __name__ == '__main__':
    import sys
    
    # Check for quick start mode
    if len(sys.argv) > 1 and sys.argv[1] == '--quick':
        port = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_SERVER_PORT
        quick_start(port=port, debug='--debug' in sys.argv)
    else:
        main_sync()