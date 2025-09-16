#!/usr/bin/env python3
"""
Setup script to help configure Google Gemini API for the clustering analysis.
"""

import os
import webbrowser
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def setup_gemini():
    """
    Help set up Google Gemini API.
    """
    print("🚀 Setting up Google Gemini API for Board Criteria Clustering")
    print("=" * 60)
    
    print("📋 Google Gemini offers a generous free tier:")
    print("  • 15 requests per minute")
    print("  • 1 million tokens per day")
    print("  • High-quality results comparable to GPT-4")
    print()
    
    # Check if API key is already set
    current_key = os.getenv("GEMINI_API_KEY")
    if current_key and current_key != "your-gemini-api-key-here":
        print(f"✅ Gemini API key already configured: {current_key[:8]}...")
        return True
    
    print("🔑 To get your Gemini API key:")
    print("1. Visit: https://makersuite.google.com/app/apikey")
    print("2. Sign in with your Google account")
    print("3. Click 'Create API Key'")
    print("4. Copy the generated key")
    print()
    
    # Ask if user wants to open the URL
    response = input("Would you like me to open the API key page in your browser? (y/N): ").strip().lower()
    if response == 'y':
        try:
            webbrowser.open("https://makersuite.google.com/app/apikey")
            print("🌐 Opening browser...")
        except:
            print("❌ Could not open browser automatically")
    
    print("\n📝 After getting your API key:")
    print("1. Edit your .env file")
    print("2. Replace 'your-gemini-api-key-here' with your actual key")
    print("3. Run: python board_criteria_analysis.py")
    
    return False


def test_gemini_connection():
    """
    Test the Gemini API connection.
    """
    print("\n🧪 Testing Gemini API connection...")
    
    try:
        import google.generativeai as genai
        
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or api_key == "your-gemini-api-key-here":
            print("❌ Gemini API key not found in .env file")
            return False
        
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-pro")
        
        # Test with a simple prompt
        response = model.generate_content("Say 'Hello, Gemini!' if you can read this.")
        print(f"✅ Gemini API working! Response: {response.text.strip()}")
        return True
        
    except Exception as e:
        print(f"❌ Gemini API test failed: {e}")
        return False


def main():
    """
    Main setup function.
    """
    # Set up Gemini
    setup_complete = setup_gemini()
    
    if setup_complete:
        # Test connection
        if test_gemini_connection():
            print("\n🎉 Gemini setup complete!")
            print("You can now run: python board_criteria_analysis.py")
        else:
            print("\n⚠️  Please check your API key and try again")
    else:
        print("\n💡 Complete the setup and run this script again to test")


if __name__ == "__main__":
    main()
