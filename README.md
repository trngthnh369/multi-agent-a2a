# Multi-Agent A2A System 🌍🤖

A sophisticated multi-agent system built on the A2A (Agent-to-Agent) protocol, featuring specialized agents for weather, accommodation, and intelligent routing with **global weather support including Vietnam**.

## 🌟 Features

### 🌤️ **Weather Agent (Global + Vietnam Support)**
- **Global Coverage**: Weather information for any location worldwide
- **Vietnam Support**: Full support for Vietnamese cities and locations
- **Multilingual**: Vietnamese and English queries
- **Real-time Data**: Current weather, forecasts, and alerts
- **SerpAPI Integration**: Powered by SerpAPI for reliable global weather data

### 🏠 **Airbnb Agent**
- Global accommodation search and booking assistance
- Property recommendations and travel planning
- Multi-language support

### 🧠 **Host Agent (Intelligent Router)**
- Smart routing between specialized agents
- Gradio-based user interface
- Session management and performance monitoring
- Vietnamese language support

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Google API Key (for GenAI models)
- SerpAPI Key (for global weather data)

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd multi-agent-A2A
```

2. **Create virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies**
```bash
uv pip install -e .
```

4. **Set up environment variables**
```bash
# Create .env file
cp .env.example .env

# Add your API keys
GOOGLE_API_KEY=your_google_api_key_here
SERPAPI_KEY=your_serpapi_key_here
```

### Get Your API Keys

- **Google API Key**: [Google AI Studio](https://aistudio.google.com/)
- **SerpAPI Key**: [SerpAPI](https://serpapi.com/) (Free tier available)

## 🌤️ Weather Agent Features

### Vietnam Locations Supported
- **Hà Nội** (Hanoi)
- **TP.HCM** (Ho Chi Minh City)
- **Đà Nẵng** (Da Nang)
- **Nha Trang**
- **Đà Lạt** (Da Lat)
- **Phú Quốc** (Phu Quoc)
- **Sa Pa** (Sa Pa)
- **Hạ Long** (Ha Long)
- **Huế** (Hue)
- **Quy Nhơn** (Quy Nhon)
- And many more...

### Global Locations
- **United States**: New York, Los Angeles, Chicago, Miami
- **Europe**: London, Paris, Berlin, Rome, Madrid
- **Asia**: Tokyo, Seoul, Beijing, Singapore, Bangkok
- **Oceania**: Sydney, Melbourne, Auckland
- **Americas**: Toronto, Mexico City, São Paulo

### Example Queries

#### Vietnamese Queries
```
"Thời tiết Hà Nội hôm nay như thế nào?"
"Nhiệt độ TP.HCM hiện tại?"
"Dự báo thời tiết Đà Nẵng tuần này?"
"Thời tiết Nha Trang có nắng không?"
```

#### English Queries
```
"What's the weather like in Tokyo?"
"Temperature in London right now?"
"Weather forecast for New York this weekend?"
"Is it raining in Paris?"
```

## 🏃‍♂️ Running the System

### Start Weather Agent
```bash
python -m weather_agent --port 8001
```

### Start Airbnb Agent
```bash
python -m airbnb_agent --port 8002
```

### Start Host Agent (Main Interface)
```bash
python -m host_agent --port 8083
```

### Test SerpAPI Weather Service
```bash
python weather_agent/test_serpapi_weather.py
```

## 🧪 Testing

### Environment Validation
```bash
# Validate environment setup
python -m weather_agent --validate-env

# Test weather API connectivity
python -m weather_agent --test-weather-api
```

### Manual Testing
```bash
# Test SerpAPI weather service
python weather_agent/test_serpapi_weather.py

# Test individual components
python -c "
from weather_agent.serpapi_weather_service import create_serpapi_weather_service
import asyncio

async def test():
    service = create_serpapi_weather_service()
    weather = await service.get_current_weather('Hà Nội')
    print(f'Hà Nội: {weather.current_temp}°C')
    await service.close()

asyncio.run(test())
"
```

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Host Agent    │    │ Weather Agent   │    │ Airbnb Agent    │
│   (Router)      │◄──►│  (SerpAPI)      │    │                 │
│                 │    │                 │    │                 │
│ - Gradio UI     │    │ - Global Weather│    │ - Accommodation │
│ - Smart Routing │    │ - Vietnam Support│    │ - Travel Help   │
│ - Session Mgmt  │    │ - Multilingual  │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                    A2A Protocol Layer                           │
│                                                                 │
│ - Agent Communication                                          │
│ - Task Management                                             │
│ - Event Streaming                                             │
│ - Health Monitoring                                           │
└─────────────────────────────────────────────────────────────────┘
```

## 🔧 Configuration

### Environment Variables
```bash
# Required
GOOGLE_API_KEY=your_google_api_key

# Recommended for full functionality
SERPAPI_KEY=your_serpapi_key

# Optional
GOOGLE_GENAI_MODEL=gemini-2.0-flash-exp
WEATHER_AGENT_URL=http://localhost:8001
AIRBNB_AGENT_URL=http://localhost:8002
HOST_AGENT_PORT=8083
```

### Agent Configuration
```python
# Weather Agent with custom settings
from weather_agent import create_weather_agent

agent = create_weather_agent(
    mcp_tools=[],
    model_name='gemini-2.0-flash-exp'
)

# Custom weather service
from weather_agent.serpapi_weather_service import create_serpapi_weather_service

service = create_serpapi_weather_service(
    api_key='your_custom_key'
)
```

## 📊 Performance & Monitoring

### Health Checks
```bash
# Check weather agent health
curl http://localhost:8001/health

# Check host agent status
curl http://localhost:8083/status
```

### Metrics
- Response times
- Success rates
- Global vs Vietnam query distribution
- Language detection accuracy
- Cache hit rates

## 🌍 Internationalization

### Supported Languages
- **Vietnamese (vi)**: Full support with Vietnamese city names
- **English (en)**: Global language support
- **Auto-detection**: Automatically detects query language

### Localization Features
- Vietnamese city name mapping
- Localized weather descriptions
- Cultural context awareness
- Regional weather patterns

## 🔒 Security

- API key management
- Rate limiting
- Input validation
- Error handling
- Secure communication protocols

## 🚀 Deployment

### Production Setup
```bash
# Install production dependencies
uv pip install -e ".[production]"

# Use production server
gunicorn -w 4 -k uvicorn.workers.UvicornWorker host_agent:app
```

### Docker Support
```bash
# Build image
docker build -t multi-agent-a2a .

# Run container
docker run -p 8083:8083 -e GOOGLE_API_KEY=xxx -e SERPAPI_KEY=xxx multi-agent-a2a
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

### Development Setup
```bash
# Install development dependencies
uv pip install -e ".[dev,test]"

# Run tests
pytest

# Code formatting
black .
isort .

# Type checking
mypy .
```

## 📝 License

MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Google AI**: For GenAI models and ADK framework
- **SerpAPI**: For global weather data access
- **A2A Protocol**: For agent communication standards
- **LangChain**: For agent orchestration
- **Gradio**: For user interface

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/your-repo/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-repo/discussions)
- **Email**: truongthinhnguyen30303@gmail.com

## 🔄 Changelog

### v2.0.0 - Global Weather Support
- ✅ Added SerpAPI integration for global weather
- ✅ Full Vietnam location support
- ✅ Multilingual queries (Vietnamese/English)
- ✅ Real-time weather data
- ✅ Weather forecasts
- ✅ Performance improvements

### v1.0.0 - Initial Release
- ✅ Basic A2A agent system
- ✅ Weather agent (US only)
- ✅ Airbnb agent
- ✅ Host agent with routing

---

**Made with ❤️ in Vietnam** 🇻🇳

*Empowering global AI agents with local Vietnamese expertise*
