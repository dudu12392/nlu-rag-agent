#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证 DOUBAO API 配置是否正确
"""

import os
import sys
from openai import OpenAI

def test_env_vars():
    """检查环境变量是否存在"""
    print("=" * 50)
    print("1. 检查环境变量...")
    print("=" * 50)
    
    required_vars = ['DOUBAO_API_KEY', 'DOUBAO_BASE_URL', 'DOUBAO_MODEL_NAME']
    missing_vars = []
    
    for var in required_vars:
        value = os.environ.get(var)
        if value:
            # 隐藏敏感信息，只显示前几位
            if 'KEY' in var:
                display_value = value[:10] + "..." if len(value) > 10 else value
            else:
                display_value = value
            print(f"✓ {var}: {display_value}")
        else:
            print(f"✗ {var}: 未设置")
            missing_vars.append(var)
    
    if missing_vars:
        print(f"\n❌ 缺少环境变量: {', '.join(missing_vars)}")
        print("请先运行: source config.ini")
        return False
    
    print("\n✓ 所有环境变量都已设置")
    return True

def test_api_connection():
    """测试 API 连接"""
    print("\n" + "=" * 50)
    print("2. 测试 API 连接...")
    print("=" * 50)
    
    try:
        client = OpenAI(
            api_key=os.environ['DOUBAO_API_KEY'],
            base_url=os.environ['DOUBAO_BASE_URL']
        )
        
        # 测试问题
        test_query = "你好，请回复'配置正确'"
        
        print(f"\n📤 发送的问题:")
        print(f"   {test_query}")
        print("\n发送测试请求...")
        
        completion = client.chat.completions.create(
            model=os.environ["DOUBAO_MODEL_NAME"],
            messages=[
                {"role": "user", "content": test_query}
            ],
            max_tokens=50
        )
        
        # 获取响应内容
        response = completion.choices[0].message.content
        
        # 获取 token 使用信息
        usage = completion.usage
        
        print(f"\n📥 接收的回答:")
        print(f"   {response}")
        
        print(f"\n📊 Token 使用情况:")
        if usage:
            print(f"   • 输入 Token (prompt_tokens): {usage.prompt_tokens}")
            print(f"   • 输出 Token (completion_tokens): {usage.completion_tokens}")
            print(f"   • 总计 Token (total_tokens): {usage.total_tokens}")
        else:
            print("   ⚠️  未获取到 token 使用信息")
        
        print("\n✅ 配置验证通过！API 连接正常")
        return True
        
    except KeyError as e:
        print(f"❌ 环境变量错误: {e}")
        return False
    except Exception as e:
        print(f"❌ API 连接失败: {e}")
        print("\n可能的原因:")
        print("  - API_KEY 不正确")
        print("  - BASE_URL 不正确")
        print("  - MODEL_NAME 不正确")
        print("  - 网络连接问题")
        return False

if __name__ == "__main__":
    print("\n开始验证 DOUBAO API 配置...\n")
    
    # 检查环境变量
    if not test_env_vars():
        sys.exit(1)
    
    # 测试 API 连接
    if not test_api_connection():
        sys.exit(1)
    
    print("\n" + "=" * 50)
    print("🎉 所有测试通过！配置正确！")
    print("=" * 50)