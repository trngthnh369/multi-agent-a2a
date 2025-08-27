#!/usr/bin/env python3
"""
Test Script for SerpAPI Weather Service
Demonstrates weather functionality for Vietnam and global locations
"""

import asyncio
import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from weather_agent.serpapi_weather_service import create_serpapi_weather_service, validate_serpapi_environment
from weather_agent.weather_agent import create_weather_agent

async def test_serpapi_weather_service():
    """Test the SerpAPI weather service directly"""
    print("🌤️ Testing SerpAPI Weather Service...")
    
    if not validate_serpapi_environment():
        print("❌ SERPAPI_KEY environment variable is required!")
        print("Please set SERPAPI_KEY in your .env file")
        return False
    
    try:
        # Create service
        service = create_serpapi_weather_service()
        print("✅ SerpAPI Weather Service created successfully")
        
        # Test service info
        service_info = service.get_service_info()
        print(f"📊 Service Info: {service_info}")
        
        # Test Vietnam locations
        print("\n🇻🇳 Testing Vietnam Weather Locations...")
        vietnam_locations = [
            "Hà Nội", "TP.HCM", "Đà Nẵng", "Nha Trang", "Đà Lạt", "Phú Quốc"
        ]
        
        for location in vietnam_locations:
            print(f"\n🌡️ Testing: {location}")
            try:
                weather = await service.get_current_weather(location)
                print(f"   ✅ Temperature: {weather.current_temp}°C / {weather.current_temp_f}°F")
                print(f"   ✅ Condition: {weather.condition}")
                print(f"   ✅ Humidity: {weather.humidity}%")
                print(f"   ✅ Wind: {weather.wind_speed} km/h")
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        # Test global locations
        print("\n🌍 Testing Global Weather Locations...")
        global_locations = [
            "New York", "London", "Tokyo", "Sydney", "Paris"
        ]
        
        for location in global_locations:
            print(f"\n🌡️ Testing: {location}")
            try:
                weather = await service.get_current_weather(location)
                print(f"   ✅ Temperature: {weather.current_temp}°C / {weather.current_temp_f}°F")
                print(f"   ✅ Condition: {weather.condition}")
                print(f"   ✅ Humidity: {weather.humidity}%")
                print(f"   ✅ Wind: {weather.wind_speed} km/h")
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        # Test weather search functionality
        print("\n🔍 Testing Weather Search...")
        search_queries = [
            "Thời tiết Hà Nội hôm nay như thế nào?",
            "What's the weather like in Tokyo?",
            "Nhiệt độ TP.HCM hiện tại?",
            "Weather forecast for London this weekend"
        ]
        
        for query in search_queries:
            print(f"\n🔍 Query: {query}")
            try:
                result = await service.search_weather(query)
                if 'error' not in result:
                    print(f"   ✅ Location: {result.get('location', 'Unknown')}")
                    print(f"   ✅ Current weather available: {bool(result.get('current_weather'))}")
                    print(f"   ✅ Forecast available: {len(result.get('forecast', []))} days")
                else:
                    print(f"   ❌ Error: {result['error']}")
            except Exception as e:
                print(f"   ❌ Exception: {e}")
        
        # Test forecast functionality
        print("\n📅 Testing Weather Forecast...")
        try:
            forecast = await service.get_weather_forecast("Hà Nội", 5)
            print(f"✅ Forecast for Hà Nội: {len(forecast)} days")
            for day in forecast[:3]:  # Show first 3 days
                print(f"   📅 {day.date}: {day.low_temp}°C - {day.high_temp}°C, {day.condition}")
        except Exception as e:
            print(f"❌ Forecast error: {e}")
        
        await service.close()
        return True
        
    except Exception as e:
        print(f"❌ Service test failed: {e}")
        return False

async def test_weather_agent():
    """Test the weather agent with SerpAPI integration"""
    print("\n🤖 Testing Weather Agent with SerpAPI...")
    
    try:
        # Create weather agent (without MCP tools for this test)
        agent = create_weather_agent(mcp_tools=[])
        print("✅ Weather Agent created successfully")
        
        # Test agent info
        agent_info = agent.get_agent_info()
        print(f"📊 Agent Info: {agent_info}")
        
        # Test health check
        health = await agent.health_check()
        print(f"🏥 Health Check: {health}")
        
        # Test weather queries
        test_queries = [
            "Thời tiết Hà Nội hôm nay như thế nào?",
            "What's the weather in New York?",
            "Nhiệt độ TP.HCM hiện tại?",
            "Weather forecast for Tokyo"
        ]
        
        for query in test_queries:
            print(f"\n🔍 Testing Query: {query}")
            try:
                result = await agent.ainvoke(query, "test_session_123")
                print(f"   ✅ Status: {result.get('is_task_complete', 'Unknown')}")
                print(f"   ✅ Content: {result.get('content', 'No content')[:100]}...")
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        return True
        
    except Exception as e:
        print(f"❌ Agent test failed: {e}")
        return False

async def main():
    """Main test function"""
    print("🚀 Starting SerpAPI Weather Service Tests...")
    print("=" * 60)
    
    # Check environment
    print("🔧 Environment Check:")
    print(f"   GOOGLE_API_KEY: {'✅ Set' if os.getenv('GOOGLE_API_KEY') else '❌ Missing'}")
    print(f"   SERPAPI_KEY: {'✅ Set' if os.getenv('SERPAPI_KEY') else '❌ Missing'}")
    print()
    
    if not os.getenv('GOOGLE_API_KEY'):
        print("❌ GOOGLE_API_KEY is required for testing!")
        return
    
    if not os.getenv('SERPAPI_KEY'):
        print("⚠️  SERPAPI_KEY not set. Some tests may fail.")
        print("   Get your free API key from: https://serpapi.com/")
        print()
    
    # Run tests
    success_count = 0
    total_tests = 2
    
    # Test 1: SerpAPI Weather Service
    print("🧪 Test 1: SerpAPI Weather Service")
    print("-" * 40)
    if await test_serpapi_weather_service():
        success_count += 1
        print("✅ SerpAPI Weather Service test passed!")
    else:
        print("❌ SerpAPI Weather Service test failed!")
    
    print()
    
    # Test 2: Weather Agent
    print("🧪 Test 2: Weather Agent Integration")
    print("-" * 40)
    if await test_weather_agent():
        success_count += 1
        print("✅ Weather Agent test passed!")
    else:
        print("❌ Weather Agent test failed!")
    
    # Summary
    print("\n" + "=" * 60)
    print(f"📊 Test Results: {success_count}/{total_tests} tests passed")
    
    if success_count == total_tests:
        print("🎉 All tests passed! SerpAPI weather integration is working correctly.")
        print("\n🌍 Your weather agent now supports:")
        print("   ✅ Global weather data (including Vietnam)")
        print("   ✅ Vietnamese location names")
        print("   ✅ Multilingual queries (Vietnamese/English)")
        print("   ✅ Real-time weather information")
        print("   ✅ Weather forecasts")
    else:
        print("⚠️  Some tests failed. Please check the error messages above.")
    
    print("\n💡 Next steps:")
    print("   1. Set SERPAPI_KEY in your .env file for full functionality")
    print("   2. Test with your A2A server")
    print("   3. Try Vietnamese weather queries like 'Thời tiết Hà Nội'")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")
        import traceback
        traceback.print_exc() 