#!/usr/bin/env python3
"""
Weather A2A Server Implementation

Khởi tạo và chạy một A2A-compliant server cho Weather Agent
với tích hợp SerpAPI (global weather, hỗ trợ Việt Nam)
"""

import asyncio
import logging
import os
import sys
import signal
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional
import argparse

import uvicorn
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentSkill

# Import components từ module weather_agent
from .weather_agent_executor import WeatherAgentExecutor, create_weather_agent_executor
from .weather_agent import WeatherAgent

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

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
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('weather_agent.log', mode='a', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

# Configuration constants
DEFAULT_HOST = 'localhost'
DEFAULT_PORT = 8001  # Cổng mặc định cho Weather Agent
DEFAULT_LOG_LEVEL = 'info'
GRACEFUL_SHUTDOWN_TIMEOUT = 30
HEALTH_CHECK_INTERVAL = 45  # Weather queries thường nhanh hơn

# Global state management
class WeatherServerState:
    """Quản lý global state của weather server"""
    def __init__(self):
        self.agent_executor: Optional[WeatherAgentExecutor] = None
        self.task_store: Optional[InMemoryTaskStore] = None
        self.request_handler: Optional[DefaultRequestHandler] = None
        self.server_start_time: float = 0
        self.shutdown_event = asyncio.Event()
        self.health_status = {'status': 'starting', 'last_check': None}
        # Weather-specific state
        self.serpapi_status = 'unknown'
        self.last_weather_fetch = None
        self.weather_request_count = 0
    
    async def test_serpapi_connectivity(self):
        """Test connectivity to SerpAPI"""
        try:
            import httpx
            serpapi_key = os.getenv('SERPAPI_KEY')
            if not serpapi_key:
                self.serpapi_status = 'missing_api_key'
                logger.warning("SERPAPI_KEY is not set")
                return False
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(
                    'https://serpapi.com/search',
                    params={
                        'api_key': serpapi_key,
                        'engine': 'google',
                        'q': 'weather Hanoi',
                        'gl': 'vn',
                        'hl': 'vi'
                    }
                )
                if response.status_code == 200:
                    self.serpapi_status = 'healthy'
                    logger.info("SerpAPI connectivity test successful")
                    return True
                else:
                    self.serpapi_status = 'degraded'
                    logger.warning(f"SerpAPI returned status {response.status_code}")
                    return False
        except Exception as e:
            self.serpapi_status = 'error'
            logger.warning(f"SerpAPI connectivity test failed: {e}")
            return False
    
    async def cleanup(self):
        """Cleanup weather server resources"""
        logger.info("Cleaning up weather server resources...")
        # No external clients to close here; executor handles its own cleanup
        logger.info("Weather server cleanup completed")

# Global weather server state
weather_server_state = WeatherServerState()

@asynccontextmanager
async def weather_app_lifespan(context: Dict[str, Any]):
    """
    Weather Application lifespan context manager
    Quản lý việc khởi tạo và dọn dẹp weather-specific resources
    """
    logger.info("Starting weather application lifespan...")
    
    try:
        # Test SerpAPI connectivity early (non-fatal)
        await weather_server_state.test_serpapi_connectivity()
        
        # Store context (compat placeholder for tools if needed later)
        context['mcp_tools'] = []
        context['weather_server_state'] = weather_server_state
        
        # Start health monitoring
        weather_health_task = asyncio.create_task(weather_health_monitor())
        
        logger.info("Weather application lifespan initialization completed")
        
        # Yield control to application
        yield
        
    except Exception as e:
        logger.error(f"Error in weather application lifespan: {e}")
        raise
    finally:
        # Cleanup phase
        logger.info("Starting weather application cleanup...")
        
        # Cancel health monitoring
        if 'weather_health_task' in locals():
            weather_health_task.cancel()
            try:
                await weather_health_task
            except asyncio.CancelledError:
                pass
        
        # Clear context
        context.clear()
        
        # Cleanup weather server state
        await weather_server_state.cleanup()
        
        logger.info("Weather application lifespan cleanup completed")

async def weather_health_monitor():
    """Background task để monitor health của weather server"""
    while not weather_server_state.shutdown_event.is_set():
        try:
            # Kiểm tra health của weather components
            health_status = await check_weather_server_health()
            weather_server_state.health_status = health_status
            
            if health_status['status'] != 'healthy':
                logger.warning(f"Weather health check failed: {health_status}")
            else:
                logger.debug("Weather health check passed")
                
        except Exception as e:
            logger.error(f"Weather health monitoring error: {e}")
            weather_server_state.health_status = {
                'status': 'error', 
                'error': str(e),
                'last_check': time.time()
            }
        
        # Wait for next health check
        try:
            await asyncio.wait_for(
                weather_server_state.shutdown_event.wait(),
                timeout=HEALTH_CHECK_INTERVAL
            )
        except asyncio.TimeoutError:
            continue

async def check_weather_server_health() -> Dict[str, Any]:
    """Kiểm tra health của weather server và các components"""
    health_data = {
        'status': 'healthy',
        'last_check': time.time(),
        'uptime': time.time() - weather_server_state.server_start_time,
        'components': {}
    }
    
    try:
        # Kiểm tra SerpAPI status
        health_data['components']['serpapi'] = {
            'status': weather_server_state.serpapi_status
        }
        
        # Kiểm tra weather agent executor
        if weather_server_state.agent_executor:
            executor_health = await weather_server_state.agent_executor.health_check()
            health_data['components']['weather_agent_executor'] = executor_health
            
            if executor_health.get('status') != 'healthy':
                health_data['status'] = 'degraded'
        
        # Kiểm tra task store
        if weather_server_state.task_store:
            health_data['components']['task_store'] = {'status': 'healthy'}
        
        # Overall health assessment
        component_statuses = [
            comp.get('status', 'unknown') 
            for comp in health_data['components'].values()
        ]
        
        if any(status == 'error' for status in component_statuses):
            health_data['status'] = 'unhealthy'
        elif any(status == 'degraded' for status in component_statuses):
            health_data['status'] = 'degraded'
        
    except Exception as e:
        health_data['status'] = 'unhealthy'
        health_data['error'] = str(e)
    
    return health_data

def get_weather_agent_card(host: str, port: int) -> AgentCard:
    """
    Tạo Weather AgentCard metadata cho A2A UI
    
    Args:
        host: Server host
        port: Server port
        
    Returns:
        AgentCard với đầy đủ weather metadata
    """
    return AgentCard(
        name='Weather Agent',
        description='Global weather information and forecasts powered by SerpAPI (supports Vietnam)',
        url=f'http://{host}:{port}/',
        version='2.0.0',
        defaultInputModes=WeatherAgent.SUPPORTED_CONTENT_TYPES,
        defaultOutputModes=WeatherAgent.SUPPORTED_CONTENT_TYPES,
        capabilities=AgentCapabilities(
            streaming=True, 
            pushNotifications=True,
            multiModalInput=False,
            multiModalOutput=False
        ),
        skills=[
            AgentSkill(
                id='current_weather',
                name='Current Weather',
                description='Get current weather conditions for any global location',
                tags=['weather', 'current', 'conditions'],
                examples=[
                    'Thời tiết Hà Nội hôm nay như thế nào?',
                    'Current temperature in Ho Chi Minh City',
                    'What\'s the weather in Tokyo right now?'
                ]
            ),
            AgentSkill(
                id='weather_forecast',
                name='Weather Forecast',
                description='Get detailed weather forecasts (hourly and daily)',
                tags=['weather', 'forecast', 'prediction'],
                examples=[
                    'Dự báo thời tiết Đà Nẵng tuần này',
                    'Weather forecast for London this weekend',
                    '7-day forecast for New York'
                ]
            ),
            AgentSkill(
                id='weather_alerts',
                name='Weather Alerts',
                description='Get weather warnings and severe weather alerts',
                tags=['weather', 'alerts', 'warnings'],
                examples=[
                    'Any weather alerts for Central Vietnam?',
                    'Storm warnings in Florida',
                    'Severe weather advisories'
                ]
            ),
            AgentSkill(
                id='weather_analysis',
                name='Weather Analysis',
                description='Explain weather conditions and provide recommendations',
                tags=['weather', 'analysis', 'recommendations'],
                examples=[
                    'Có nên mang ô khi đến Hà Nội hôm nay?',
                    'Best time to visit the beach this week',
                    'Explain what a heat index means'
                ]
            )
        ],
        metadata={
            'author': 'Thinh Nguyen Truong',
            'category': 'Weather & Environment',
            'data_source': 'SerpAPI',
            'supported_regions': ['Global', 'Vietnam'],
            'supported_languages': ['en', 'vi'],
            'model': 'gemini-2.0-flash-exp',
            'last_updated': time.strftime('%Y-%m-%d'),
            'coverage': 'Worldwide',
            'update_frequency': 'real-time'
        }
    )

def setup_weather_signal_handlers():
    """Setup graceful shutdown signal handlers cho weather server"""
    def signal_handler(signum, frame):
        logger.info(f"Weather server received signal {signum}, initiating graceful shutdown...")
        weather_server_state.shutdown_event.set()
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

async def run_weather_server_async(
    host: str = DEFAULT_HOST, 
    port: int = DEFAULT_PORT, 
    log_level: str = DEFAULT_LOG_LEVEL
):
    """
    Chạy Weather A2A server với đầy đủ tính năng production
    
    Args:
        host: Server host address
        port: Server port (default: 8001)
        log_level: Logging level
    """
    weather_server_state.server_start_time = time.time()
    app_context: Dict[str, Any] = {}
    
    logger.info(f"Starting Weather A2A Server on {host}:{port}")
    
    try:
        # Setup signal handlers
        setup_weather_signal_handlers()
        
        async with weather_app_lifespan(app_context):
            # Không dùng MCP tools nữa (SerpAPI trực tiếp)
            mcp_tools: List[Any] = []
            logger.info("Using SerpAPI for weather data (no MCP tools)")
            
            # Khởi tạo Weather Agent Executor
            weather_server_state.agent_executor = create_weather_agent_executor(
                mcp_tools=mcp_tools,
                model_name='gemini-2.0-flash-exp',  # Tối ưu cho tốc độ và chi phí
                max_retry_attempts=3,
                timeout_seconds=360  # Weather queries nhanh hơn
            )
            logger.info("Weather Agent Executor initialized successfully")
            
            # Khởi tạo Task Store
            weather_server_state.task_store = InMemoryTaskStore()
            logger.info("Weather Task Store initialized")
            
            # Khởi tạo Request Handler
            weather_server_state.request_handler = DefaultRequestHandler(
                agent_executor=weather_server_state.agent_executor,
                task_store=weather_server_state.task_store,
            )
            logger.info("Weather Request Handler initialized")
            
            # Tạo Weather A2A Application
            a2a_server = A2AStarletteApplication(
                agent_card=get_weather_agent_card(host, port),
                http_handler=weather_server_state.request_handler,
            )
            
            # Build ASGI app
            asgi_app = a2a_server.build()
            logger.info("Weather A2A Server application built successfully")
            
            # Cấu hình Uvicorn server
            config = uvicorn.Config(
                app=asgi_app,
                host=host,
                port=port,
                log_level=log_level.lower(),
                lifespan='auto',
                access_log=True,
                server_header=False,  # Security: don't expose server info
                date_header=False,    # Security: don't expose date
                # Weather-specific optimizations
                loop='asyncio',
                http='httptools',
            )
            
            # Tạo server instance
            server = uvicorn.Server(config)
            
            logger.info(f"🌤️  Weather A2A Server starting on http://{host}:{port}")
            logger.info(f"📊 Health monitoring enabled with {HEALTH_CHECK_INTERVAL}s interval")
            logger.info(f"🌐 SerpAPI status: {weather_server_state.serpapi_status}")
            logger.info(f"🤖 Model: gemini-2.0-flash-exp (optimized for speed & cost)")
            
            # Chạy server với graceful shutdown
            try:
                await server.serve()
            except KeyboardInterrupt:
                logger.info("Received keyboard interrupt, shutting down weather server...")
            finally:
                weather_server_state.shutdown_event.set()
                
    except Exception as e:
        logger.error(f"Fatal error in weather server: {e}")
        raise
    finally:
        logger.info("Weather server shutdown completed")

def validate_weather_environment() -> bool:
    """Validate environment variables và dependencies cho weather service"""
    required_env_vars = [
        'GOOGLE_API_KEY',
        'SERPAPI_KEY',
    ]
    
    optional_env_vars = [
        'GOOGLE_GENAI_MODEL'
    ]
    
    missing_required = []
    for var in required_env_vars:
        if not os.getenv(var):
            missing_required.append(var)
    
    if missing_required:
        logger.error(f"Missing required environment variables: {missing_required}")
        return False
    
    # Log optional variables status
    for var in optional_env_vars:
        value = os.getenv(var)
        if value:
            logger.info(f"✅ {var}: configured")
        else:
            logger.info(f"ℹ️  {var}: using default (optional)")
    
    return True

def create_weather_argument_parser() -> argparse.ArgumentParser:
    """Tạo argument parser cho weather server command line interface"""
    parser = argparse.ArgumentParser(
        description='Weather A2A Server - AI Assistant for global weather information (SerpAPI)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--host',
        type=str,
        default=DEFAULT_HOST,
        help='Weather server host address'
    )
    
    parser.add_argument(
        '--port',
        type=int,
        default=DEFAULT_PORT,
        help='Weather server port number (default: 8001)'
    )
    
    parser.add_argument(
        '--log-level',
        type=str,
        default=DEFAULT_LOG_LEVEL,
        choices=['debug', 'info', 'warning', 'error', 'critical'],
        help='Logging level'
    )
    
    parser.add_argument(
        '--validate-env',
        action='store_true',
        help='Validate environment variables and exit'
    )
    
    parser.add_argument(
        '--test-serpapi',
        action='store_true',
        help='Test SerpAPI connectivity and exit'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version='Weather A2A Server 2.0.0 (SerpAPI)'
    )
    
    return parser

async def test_serpapi_connectivity():
    """Test SerpAPI connectivity"""
    try:
        logger.info("Testing SerpAPI connectivity...")
        success = await weather_server_state.test_serpapi_connectivity()
        print(f"✅ SerpAPI Status: {weather_server_state.serpapi_status}")
        return success
    except Exception as e:
        print(f"❌ SerpAPI test failed: {e}")
        return False

def main():
    """
    Main entry point cho Weather A2A Server
    """
    # Parse command line arguments
    parser = create_weather_argument_parser()
    args = parser.parse_args()
    
    # Setup logging level
    numeric_level = getattr(logging, args.log_level.upper(), None)
    if isinstance(numeric_level, int):
        logging.getLogger().setLevel(numeric_level)
    
    # Validate environment if requested
    if args.validate_env:
        if validate_weather_environment():
            print("✅ Weather environment validation passed")
            sys.exit(0)
        else:
            print("❌ Weather environment validation failed")
            sys.exit(1)
    
    # Test SerpAPI if requested
    if args.test_serpapi:
        success = asyncio.run(test_serpapi_connectivity())
        sys.exit(0 if success else 1)
    
    # Validate environment before starting
    if not validate_weather_environment():
        logger.error("Weather environment validation failed. Use --validate-env to check requirements.")
        sys.exit(1)
    
    # Print startup banner
    print("""
    ╔══════════════════════════════════════════════╗
    ║         Weather A2A Server v2.0.0            ║
    ║  Global Weather Information (via SerpAPI)     ║
    ║          Vietnam Support Included             ║
    ╚══════════════════════════════════════════════╝
    """)
    
    try:
        # Run weather server
        asyncio.run(run_weather_server_async(
            host=args.host,
            port=args.port,
            log_level=args.log_level
        ))
    except KeyboardInterrupt:
        logger.info("Weather server interrupted by user")
    except Exception as e:
        logger.error(f"Weather server failed to start: {e}")
        sys.exit(1)

# Weather health check endpoint để external monitoring
async def weather_health_endpoint():
    """Weather-specific health check endpoint cho external monitoring"""
    health_data = weather_server_state.health_status.copy()
    
    # Add weather-specific health information
    health_data.update({
        'serpapi_status': weather_server_state.serpapi_status,
        'weather_request_count': weather_server_state.weather_request_count,
        'last_weather_fetch': weather_server_state.last_weather_fetch,
        'server_type': 'weather',
        'supported_regions': ['Global', 'Vietnam'],
        'data_source': 'SerpAPI'
    })
    
    return health_data

# Weather-specific utility functions
# (Removed US-only helpers; global support handled in agent/service)

def format_weather_response(response: str) -> str:
    """Format weather response cho better readability"""
    # Có thể thêm weather-specific formatting
    if 'temperature' in response.lower():
        response = response.replace('°F', '°F 🌡️')
    if 'rain' in response.lower() or 'precipitation' in response.lower():
        response = response.replace('rain', 'rain 🌧️')
    if 'sunny' in response.lower() or 'clear' in response.lower():
        response = response.replace('sunny', 'sunny ☀️')
    if 'cloudy' in response.lower():
        response = response.replace('cloudy', 'cloudy ☁️')
    if 'snow' in response.lower():
        response = response.replace('snow', 'snow ❄️')
    
    return response

if __name__ == "__main__":
    main()