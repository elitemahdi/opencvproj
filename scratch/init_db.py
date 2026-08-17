import asyncio
import asyncpg

async def init():
    try:
        conn = await asyncpg.connect('postgresql://postgres:12345678@localhost:5432/postgres')
        exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = 'zone_security'")
        if not exists:
            await conn.execute('CREATE DATABASE zone_security')
            print("Successfully created database 'zone_security'")
        else:
            print("Database 'zone_security' already exists")
        await conn.close()
    except Exception as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    asyncio.run(init())
