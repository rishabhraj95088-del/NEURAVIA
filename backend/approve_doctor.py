
from getpass import getpass

from sqlalchemy import select
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from backend.database import SessionLocal
from backend.models import User, AuditLog


def main():
    db = SessionLocal()

    try:
        print("\nNEURAVIA — Administrator Doctor Approval\n")

        admin_email = input("Administrator email: ").strip().lower()
        admin_password = getpass("Administrator password: ")

        admin = db.scalar(
            select(User).where(User.email == admin_email)
        )

        if (
            admin is None
            or admin.role != "admin"
            or admin.account_status != "active"
            or not admin.is_active
        ):
            print("ERROR: Active administrator account required.")
            return

        try:
            PasswordHasher().verify(
                admin.password_hash,
                admin_password
            )
        except VerifyMismatchError:
            print("ERROR: Incorrect administrator password.")
            return

        target_email = input(
            "\nDoctor account email to approve: "
        ).strip().lower()

        doctor = db.scalar(
            select(User).where(User.email == target_email)
        )

        if doctor is None:
            print("ERROR: Target account not found.")
            return

        if doctor.role == "admin":
            print("ERROR: Administrator accounts cannot be modified here.")
            return

        print("\nAccount details:")
        print("ID:", doctor.id)
        print("Name:", doctor.full_name)
        print("Email:", doctor.email)
        print("Current role:", doctor.role)
        print("Current status:", doctor.account_status)

        confirmation = input(
            "\nType APPROVE to authorize this account as a doctor: "
        )

        if confirmation != "APPROVE":
            print("Approval cancelled.")
            return

        doctor.role = "doctor"
        doctor.account_status = "active"
        doctor.is_active = True

        db.add(
            AuditLog(
                user_id=admin.id,
                action="admin_approved_doctor_account",
                resource_type="user",
                resource_id=str(doctor.id),
            )
        )

        db.commit()

        print("\nSUCCESS: Doctor account approved.")
        print("User ID:", doctor.id)
        print("Role:", doctor.role)
        print("Status:", doctor.account_status)

    except Exception as error:
        db.rollback()
        print("\nApproval failed:", error)

    finally:
        db.close()


if __name__ == "__main__":
    main()
