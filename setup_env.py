#!/usr/bin/env python3
"""
Setup script to help create the .env file for OpenAI API key.
"""

import os
import shutil


def setup_env_file():
    """
    Help set up the .env file with OpenAI API key.
    """
    print("🔧 Setting up environment configuration...")
    
    # Check if .env already exists
    if os.path.exists('.env'):
        print("⚠️  .env file already exists!")
        response = input("Do you want to overwrite it? (y/N): ").strip().lower()
        if response != 'y':
            print("✅ Keeping existing .env file")
            return
    
    # Copy template to .env
    if os.path.exists('env_template.txt'):
        shutil.copy('env_template.txt', '.env')
        print("✅ Created .env file from template")
    else:
        # Create .env file directly
        with open('.env', 'w') as f:
            f.write("# OpenAI API Configuration\n")
            f.write("# Get your API key from: https://platform.openai.com/api-keys\n")
            f.write("OPENAI_API_KEY=your-openai-api-key-here\n\n")
            f.write("# Optional: Override default models\n")
            f.write("# OPENAI_MODEL=gpt-4\n")
            f.write("# TRANSFORMER_MODEL=all-mpnet-base-v2\n")
        print("✅ Created .env file")
    
    print("\n📝 Next steps:")
    print("1. Edit the .env file and replace 'your-openai-api-key-here' with your actual API key")
    print("2. Get your API key from: https://platform.openai.com/api-keys")
    print("3. Run: python board_criteria_analysis.py")
    
    # Try to open the file for editing
    try:
        if os.name == 'nt':  # Windows
            os.system('notepad .env')
        elif os.name == 'posix':  # macOS/Linux
            editor = os.environ.get('EDITOR', 'nano')
            os.system(f'{editor} .env')
    except:
        print("💡 You can edit the .env file with any text editor")


def check_env_setup():
    """
    Check if the .env file is properly configured.
    """
    print("\n🔍 Checking environment setup...")
    
    if not os.path.exists('.env'):
        print("❌ .env file not found")
        return False
    
    # Load and check the .env file
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key or api_key == 'your-openai-api-key-here':
        print("❌ OpenAI API key not properly set in .env file")
        return False
    
    print("✅ .env file is properly configured")
    print(f"✅ OpenAI API key found: {api_key[:8]}...")
    return True


def main():
    """
    Main setup function.
    """
    print("🚀 Board Criteria Clustering - Environment Setup")
    print("=" * 50)
    
    # Set up .env file
    setup_env_file()
    
    # Check setup
    if check_env_setup():
        print("\n🎉 Environment setup complete!")
        print("You can now run: python board_criteria_analysis.py")
    else:
        print("\n⚠️  Please complete the .env file setup and run this script again")


if __name__ == "__main__":
    main()
