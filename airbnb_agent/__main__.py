#!/usr/bin/env python3
"""
Airbnb A2A Server Implementation

Khởi tạo và chạy một A2A-compliant server cho Airbnb Agent
với đầy đủ tính năng production-ready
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
from langchain_mcp_adapters.client import MultiServerMCPClient

# Import components từ module airbnb_agent
from .airbnb_agent_executor import AirbnbAgentExecutor, create_airbnb_agent_executor
from .airbnb_agent import AirbnbAgent

# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('airbnb_agent.log', mode='a')
    ]
)
logger = logging.getLogger(__name__)

# Configuration constants
DEFAULT_HOST = 'localhost'
DEFAULT_PORT = 8002
DEFAULT_LOG_LEVEL = 'info'
GRACEFUL_SHUTDOWN_TIMEOUT = 30
HEALTH_CHECK_INTERVAL = 60

# MCP Server Configurations
SERVER_CONFIGS = [
    {
        'name': 'airbnb_mcp',
        'uri': os.getenv('AIRBNB_MCP_URI', 'sse://localhost:3000/airbnb'),
        'transport': 'sse',
        'timeout': 30
    }
    # Có thể thêm các MCP servers khác ở đây
]

# Global state management
class ServerState:
    """Quản lý global state của server"""
    def __init__(self):
        self.mcp_client: Optional[MultiServerMCPClient] = None
        self.mcp_tools: List[Any] = []
        self.agent_executor: Optional[AirbnbAgentExecutor] = None
        self.task_store: Optional[InMemoryTaskStore] = None
        self.request_handler: Optional[DefaultRequestHandler] = None
        self.server_start_time: float = 0
        self.shutdown_event = asyncio.Event()
        self.health_status = {'status': 'starting', 'last_check': None}
    
    async def initialize_mcp_client(self):
        """Khởi tạo MCP client và load tools"""
        try:
            logger.info("Initializing MCP client...")
            self.mcp_client = MultiServerMCPClient(SERVER_CONFIGS)
            self.mcp_tools = await self.mcp_client.get_tools()
            logger.info(f"Successfully loaded {len(self.mcp_tools)} MCP tools")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize MCP client: {e}")
            self.mcp_tools = []  # Fallback to empty tools
            return False
    
    async def cleanup(self):
        """Cleanup resources"""
        logger.info("Cleaning up server resources...")
        
        if self.mcp_client:
            try:
                await self.mcp_client.__aexit__(None, None, None)
                logger.info("MCP client cleaned up successfully")
            except Exception as e:
                logger.error(f"Error cleaning up MCP client: {e}")
        
        if self.task_store:
            # Có thể thêm cleanup logic cho task store
            pass
        
        logger.info("Server cleanup completed")

# Global server state
server_state = ServerState()

@asynccontextmanager
async def app_lifespan(context: Dict[str, Any]):
    """
    Application lifespan context manager
    Quản lý việc khởi tạo và dọn dẹp resources
    """
    logger.info("Starting application lifespan...")
    
    try:
        # Khởi tạo MCP client và tools
        success = await server_state.initialize_mcp_client()
        if not success:
            logger.warning("MCP client initialization failed, continuing with limited functionality")
        
        # Store tools trong context
        context['mcp_tools'] = server_state.mcp_tools
        context['server_state'] = server_state
        
        # Start health monitoring
        health_task = asyncio.create_task(health_monitor())
        
        logger.info("Application lifespan initialization completed")
        
        # Yield control to application
        yield
        
    except Exception as e:
        logger.error(f"Error in application lifespan: {e}")
        raise
    finally:
        # Cleanup phase
        logger.info("Starting application cleanup...")
        
        # Cancel health monitoring
        if 'health_task' in locals():
            health_task.cancel()
            try:
                await health_task
            except asyncio.CancelledError:
                pass
        
        # Clear context
        context.clear()
        
        # Cleanup server state
        await server_state.cleanup()
        
        logger.info("Application lifespan cleanup completed")

async def health_monitor():
    """Background task để monitor health của server"""
    while not server_state.shutdown_event.is_set():
        try:
            # Kiểm tra health của các components
            health_status = await check_server_health()
            server_state.health_status = health_status
            
            if health_status['status'] != 'healthy':
                logger.warning(f"Health check failed: {health_status}")
            else:
                logger.debug("Health check passed")
                
        except Exception as e:
            logger.error(f"Health monitoring error: {e}")
            server_state.health_status = {
                'status': 'error', 
                'error': str(e),
                'last_check': time.time()
            }
        
        # Wait for next health check
        try:
            await asyncio.wait_for(
                server_state.shutdown_event.wait(),
                timeout=HEALTH_CHECK_INTERVAL
            )
        except asyncio.TimeoutError:
            continue

async def check_server_health() -> Dict[str, Any]:
    """Kiểm tra health của server và các components"""
    health_data = {
        'status': 'healthy',
        'last_check': time.time(),
        'uptime': time.time() - server_state.server_start_time,
        'components': {}
    }
    
    try:
        # Kiểm tra MCP tools
        health_data['components']['mcp'] = {
            'status': 'healthy' if server_state.mcp_tools else 'degraded',
            'tools_count': len(server_state.mcp_tools)
        }
        
        # Kiểm tra agent executor
        if server_state.agent_executor:
            executor_health = await server_state.agent_executor.health_check()
            health_data['components']['agent_executor'] = executor_health
            
            if executor_health.get('status') != 'healthy':
                health_data['status'] = 'degraded'
        
        # Kiểm tra task store
        if server_state.task_store:
            # Có thể thêm health check cho task store
            health_data['components']['task_store'] = {'status': 'healthy'}
        
    except Exception as e:
        health_data['status'] = 'unhealthy'
        health_data['error'] = str(e)
    
    return health_data

def get_agent_card(host: str, port: int) -> AgentCard:
    """
    Tạo AgentCard metadata cho A2A UI
    
    Args:
        host: Server host
        port: Server port
        
    Returns:
        AgentCard với đầy đủ metadata
    """
    return AgentCard(
        name='Airbnb Agent',
        description='Advanced AI assistant for searching and booking Airbnb accommodations worldwide',
        url=f'http://{host}:{port}/',
        version='1.2.0',
        defaultInputModes=AirbnbAgent.SUPPORTED_CONTENT_TYPES,
        defaultOutputModes=AirbnbAgent.SUPPORTED_CONTENT_TYPES,
        capabilities=AgentCapabilities(
            streaming=True, 
            pushNotifications=True,
            multiModalInput=False,
            multiModalOutput=False
        ),
        skills=[
            AgentSkill(
                id='airbnb_search',
                name='Search Airbnb Properties',
                description='Search for available Airbnb properties by location, dates, and preferences',
                tags=['travel', 'accommodation', 'search'],
                examples=[
                    'Find a 2-bedroom apartment in Paris for next weekend',
                    'Search for pet-friendly places in New York',
                    'Show me beach houses in California under $200/night'
                ]
            ),
            AgentSkill(
                id='airbnb_booking_help',
                name='Booking Assistance',
                description='Help with Airbnb booking processes and requirements',
                tags=['travel', 'booking', 'assistance'],
                examples=[
                    'Help me understand the cancellation policy',
                    'What documents do I need for check-in?',
                    'Explain the additional fees'
                ]
            ),
            AgentSkill(
                id='airbnb_recommendations',
                name='Property Recommendations',
                description='Get personalized recommendations based on preferences and budget',
                tags=['travel', 'recommendations', 'personalized'],
                examples=[
                    'Recommend family-friendly places in Tokyo',
                    'Find romantic getaways under $300/night',
                    'Suggest unique stays with great reviews'
                ]
            )
        ],
        metadata={
            'author': 'AI Vietnam',
            'category': 'Travel & Accommodation',
            'supported_languages': ['en', 'vi'],
            'region_support': 'global',
            'last_updated': time.strftime('%Y-%m-%d')
        }
    )

def setup_signal_handlers():
    """Setup graceful shutdown signal handlers"""
    def signal_handler(signum, frame):
        logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        server_state.shutdown_event.set()
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

async def run_server_async(
    host: str = DEFAULT_HOST, 
    port: int = DEFAULT_PORT, 
    log_level: str = DEFAULT_LOG_LEVEL
):
    """
    Chạy A2A server với đầy đủ tính năng production
    
    Args:
        host: Server host address
        port: Server port
        log_level: Logging level
    """
    server_state.server_start_time = time.time()
    app_context: Dict[str, Any] = {}
    
    logger.info(f"Starting Airbnb A2A Server on {host}:{port}")
    
    try:
        # Setup signal handlers
        setup_signal_handlers()
        
        async with app_lifespan(app_context):
            # Lấy MCP tools từ context
            mcp_tools = app_context.get('mcp_tools', [])
            logger.info(f"Loaded {len(mcp_tools)} MCP tools")
            
            # Khởi tạo Agent Executor
            server_state.agent_executor = create_airbnb_agent_executor(
                mcp_tools=mcp_tools,
                max_retry_attempts=3,
                timeout_seconds=300
            )
            logger.info("Agent Executor initialized successfully")
            
            # Khởi tạo Task Store
            server_state.task_store = InMemoryTaskStore()
            logger.info("Task Store initialized")
            
            # Khởi tạo Request Handler
            server_state.request_handler = DefaultRequestHandler(
                agent_executor=server_state.agent_executor,
                task_store=server_state.task_store,
            )
            logger.info("Request Handler initialized")
            
            # Tạo A2A Application
            a2a_server = A2AStarletteApplication(
                agent_card=get_agent_card(host, port),
                http_handler=server_state.request_handler,
            )
            
            # Build ASGI app
            asgi_app = a2a_server.build()
            logger.info("A2A Server application built successfully")
            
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
                # SSL configuration (nếu cần)
                # ssl_keyfile="path/to/keyfile",
                # ssl_certfile="path/to/certfile",
            )
            
            # Tạo server instance
            server = uvicorn.Server(config)
            
            logger.info(f"🚀 Airbnb A2A Server starting on http://{host}:{port}")
            logger.info(f"📊 Health monitoring enabled with {HEALTH_CHECK_INTERVAL}s interval")
            logger.info(f"🛠️  Loaded {len(mcp_tools)} MCP tools")
            
            # Chạy server với graceful shutdown
            try:
                await server.serve()
            except KeyboardInterrupt:
                logger.info("Received keyboard interrupt, shutting down...")
            finally:
                server_state.shutdown_event.set()
                
    except Exception as e:
        logger.error(f"Fatal error in server: {e}")
        raise
    finally:
        logger.info("Server shutdown completed")

def validate_environment() -> bool:
    """Validate environment variables và dependencies"""
    required_env_vars = [
        'GOOGLE_API_KEY',
        'GOOGLE_GENAI_MODEL'
    ]
    
    missing_vars = []
    for var in required_env_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {missing_vars}")
        return False
    
    return True

def create_argument_parser() -> argparse.ArgumentParser:
    """Tạo argument parser cho command line interface"""
    parser = argparse.ArgumentParser(
        description='Airbnb A2A Server - AI Assistant for Airbnb accommodation searches',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--host',
        type=str,
        default=DEFAULT_HOST,
        help='Server host address'
    )
    
    parser.add_argument(
        '--port',
        type=int,
        default=DEFAULT_PORT,
        help='Server port number'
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
        '--version',
        action='version',
        version='Airbnb A2A Server 1.2.0'
    )
    
    return parser

def main():
    """
    Main entry point cho Airbnb A2A Server
    """
    # Parse command line arguments
    parser = create_argument_parser()
    args = parser.parse_args()
    
    # Setup logging level
    numeric_level = getattr(logging, args.log_level.upper(), None)
    if isinstance(numeric_level, int):
        logging.getLogger().setLevel(numeric_level)
    
    # Validate environment if requested
    if args.validate_env:
        if validate_environment():
            print("✅ Environment validation passed")
            sys.exit(0)
        else:
            print("❌ Environment validation failed")
            sys.exit(1)
    
    # Validate environment before starting
    if not validate_environment():
        logger.error("Environment validation failed. Use --validate-env to check requirements.")
        sys.exit(1)
    
    # Print startup banner
    print("""
    ╔══════════════════════════════════════════════╗
    ║          Airbnb A2A Server v1.2.0            ║
    ║        AI Assistant for Accommodations       ║
    ╚══════════════════════════════════════════════╝
    """)
    
    try:
        # Run server
        asyncio.run(run_server_async(
            host=args.host,
            port=args.port,
            log_level=args.log_level
        ))
    except KeyboardInterrupt:
        logger.info("Server interrupted by user")
    except Exception as e:
        logger.error(f"Server failed to start: {e}")
        sys.exit(1)

# Health check endpoint để external monitoring
async def health_endpoint():
    """Health check endpoint cho external monitoring"""
    return server_state.health_status

if __name__ == "__main__":
    main()