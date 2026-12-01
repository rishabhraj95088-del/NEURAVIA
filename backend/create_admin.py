from getpass import getpass

from sqlalchemy import select

from backend.database import SessionLocal
from backend.models import User, AuditLog
from argon2 import PasswordHasher


def main():
    db = SessionLocal()

    try:
        existing_admin = db.scalar(
            select(User).where(User.role == "admin")
        )

        if existing_admin:
            print("An administrator already exists. Setup cancelled.")
            return

        full_name = input("Administrator full name: ").strip()
        email = input("Administrator email: ").strip().lower()
        password = getpass("Administrator password (minimum 12 characters): ")
        confirm = getpass("Confirm password: ")

        if len(full_name) < 2:
            raise ValueError("Full name must contain at least 2 characters.")

        if "@" not in email or "." not in email.split("@")[-1]:
            raise ValueError("Enter a valid email address.")

        if len(password) < 12:
            raise ValueError("Password must contain at least 12 characters.")

        if password != confirm:
            raise ValueError("Passwords do not match.")

        if db.scalar(select(User).where(User.email == email)):
            raise ValueError("This email address is already registered.")

        admin = User(
            full_name=full_name,
            email=email,
            password_hash=PasswordHasher().hash(password),
            role="admin",
            account_status="active",
            is_active=True,
        )

        db.add(admin)
        db.flush()

        db.add(
            AuditLog(
                user_id=admin.id,
                action="initial_admin_created",
                resource_type="user",
                resource_id=str(admin.id),
            )
        )

        db.commit()

        print("\nAdministrator created successfully.")
        print("Admin ID:", admin.id)
        print("Email:", admin.email)
        print("Role:", admin.role)
        print("\nKeep these credentials private.")

    except Exception as error:
        db.rollback()
        print("\nAdministrator setup failed:", error)

    finally:
        db.close()


if __name__ == "__main__":
    main()
