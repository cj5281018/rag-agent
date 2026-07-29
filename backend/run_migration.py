"""运行数据迁移"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.makedirs("storage/milvus", exist_ok=True)
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from app.core.db_migration import main
main()
